"""Germinal's run_germinal.py (commit 1e1c1a5) with three additions.

  - A time budget. GERMINAL_MAX_RUNTIME_SECONDS is the design time allowed (0 or unset: no budget, the
    run ends at max_trajectories). The loop stops between trajectories once the time used reaches it.
    Time used is kept in clock files (budget_clock.py) in the run's output folder, so a restarted run continues
    with what is left. In each attempt the clock starts when the first trajectory's hallucination step has
    finished, so model loading and that step are not counted.
  - A framework per trajectory. When GERMINAL_FRAMEWORKS_BUNDLE names a JSON list of frameworks, each
    trajectory draws one with a generator seeded by the trajectory's seed and designs on it. Each
    design records its `framework` and the worker's `cumulative_gpu_seconds`.
  - Two fixes for Protenix 1.0.0, which writes two-character chain ids (A0, B0) that Germinal's score
    extraction cannot read; they are shortened to A and B.

Everything else is run_germinal.py as it is.

run_germinal.py is part of Germinal (https://github.com/SantiagoMille/germinal), licensed under the
Apache License, Version 2.0; a copy is in ../LICENSE-Germinal. This file is a modified version of it.
"""

import os
import time
from omegaconf import DictConfig
import hydra
import pyrosetta as pr
import numpy as np
import torch

from germinal.design.design import germinal_design
from germinal.filters import filter_utils, redesign
from germinal.utils import utils, config
from germinal.utils.io import Trajectory

# The budget clock module sits next to this file in /workspace, which is the working directory.
from budget_clock import read_consumed, write_consumed, budget_exhausted


def _install_pdbio_chain_shim():
    """Make Bio.PDB.PDBIO.save shorten chain ids longer than one character to their first character
    (A0 -> A, B0 -> B) before writing. PDB files allow one character; Protenix 1.0.0's CIF has two. Chains
    with one-character ids are written as before.
    """
    from Bio.PDB import PDBIO
    if getattr(PDBIO, "_protenix_chain_shim", False):
        return
    _orig_save = PDBIO.save

    def _save(self, *args, **kwargs):
        struct = getattr(self, "structure", None)
        if struct is not None and hasattr(struct, "get_chains"):
            for ch in list(struct.get_chains()):
                if isinstance(ch.id, str) and len(ch.id) > 1:
                    ch.id = ch.id[0]
        return _orig_save(self, *args, **kwargs)

    PDBIO.save = _save
    PDBIO._protenix_chain_shim = True
    print("=== PDBIO chain shim installed (Protenix 2-char chain ids A0/B0 -> A/B on PDB save) ===")


def _install_protenix_cif_chain_shim():
    """Make germinal.filters.protenix.extract_protenix_scores first rewrite the design's Protenix CIFs so
    that label_asym_id and auth_asym_id are one character (A0 -> A, B0 -> B). The ipsae tool it runs on
    those CIFs fails on two-character ids. Coordinates are not changed.
    """
    import germinal.filters.protenix as _gp
    if getattr(_gp, "_cif_chain_shim", False):
        return
    import glob
    _orig = _gp.extract_protenix_scores

    def _rename_cifs(scope_dir):
        for cif in glob.glob(os.path.join(scope_dir, "**", "*.cif"), recursive=True):
            try:
                lines = open(cif).read().splitlines()
                cols = [ln.strip() for ln in lines if ln.startswith("_atom_site.")]
                idxs = [cols.index(c) for c in ("_atom_site.label_asym_id", "_atom_site.auth_asym_id")
                        if c in cols]
                if not idxs:
                    continue
                changed, out = False, []
                for ln in lines:
                    if ln.startswith(("ATOM ", "ATOM\t", "HETATM")):
                        t = ln.split()
                        for ix in idxs:
                            if ix < len(t) and len(t[ix]) > 1 and t[ix][0].isalpha():
                                t[ix] = t[ix][0]
                                changed = True
                        out.append(" ".join(t))
                    else:
                        out.append(ln)
                if changed:
                    with open(cif, "w") as fh:
                        fh.write("\n".join(out) + "\n")
            except OSError:
                pass

    def _patched(output_dir, design_name, *a, **k):
        # only this design's output folder
        _rename_cifs(os.path.join(output_dir, design_name))
        return _orig(output_dir, design_name, *a, **k)

    _gp.extract_protenix_scores = _patched
    _gp._cif_chain_shim = True
    print("=== protenix CIF chain shim installed (A0/B0 -> A/B before extract + ipsae) ===")


_install_pdbio_chain_shim()
_install_protenix_cif_chain_shim()


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    # process hydra configuration
    processed_cfg = config.process_config(cfg)
    # get the individual settings
    prelim_run_settings, target_settings, initial_filters, final_filters = (
        processed_cfg.values()
    )
    # initialize run. adds design_path to run_settings
    io, run_settings = config.initialize_germinal_run(
        prelim_run_settings, target_settings
    )

    io.save_run_config(run_settings, target_settings)
    # initialize pyrosetta
    pr.init(
        f"-ignore_unrecognized_res -ignore_zero_occupancy -mute all "
        f"-holes:dalphaball {run_settings['dalphaball_path']} "
        f"-corrections::beta_nov16 true -relax:default_repeats 1"
    )
    print(f"============================\nExperiment name: {run_settings['experiment_name']}\n============================")
    print(f"Processed config: {target_settings}\n{initial_filters}\n{final_filters}")

    # Load the framework bundle, if one is given, and write each framework's chain A as a PDB.
    # germinal_design reads the scaffold settings from run_settings on every call.
    frameworks = None
    _bundle_path = os.environ.get("GERMINAL_FRAMEWORKS_BUNDLE", "")
    if _bundle_path:
        import json as _json
        from Bio import PDB as _PDB
        frameworks = _json.load(open(_bundle_path))
        pdb_dir = run_settings.get("pdb_dir", "pdbs")
        os.makedirs(pdb_dir, exist_ok=True)

        class _ChainA(_PDB.Select):
            def accept_chain(self, chain):
                return chain.id == "A"
        for fw in frameworks:
            cif_p = os.path.join(pdb_dir, f"_fwcif_{fw['name']}.cif")
            with open(cif_p, "w") as _fh:
                _fh.write(fw["cif"])
            st = _PDB.MMCIFParser(QUIET=True).get_structure(fw["name"], cif_p)
            io_pdb = _PDB.PDBIO()
            io_pdb.set_structure(st)
            fw["pdb_path"] = os.path.join(pdb_dir, f"_fw_{fw['name']}.pdb")
            io_pdb.save(fw["pdb_path"], _ChainA())  # chain A is the VHH
        print(f"=== per-design framework sampling ON: {len(frameworks)} frameworks loaded + converted ===")

    def _apply_framework(fw):
        """Set run_settings to design on this framework's scaffold (built once per framework, cached)."""
        complex_p = os.path.join(run_settings.get("pdb_dir", "pdbs"),
                                 f"{target_settings['target_name']}_fw_{fw['name']}.pdb")
        if not os.path.exists(complex_p):
            utils.create_starting_structure(
                complex_p, fw["pdb_path"], target_settings["target_pdb_path"],
                binder_chain=target_settings.get("binder_chain", "B"),
                target_chain=target_settings.get("target_chain", "A"))
        run_settings["starting_pdb_complex"] = complex_p
        run_settings["starting_binder_seq"] = utils.get_sequence_from_pdb(complex_p)[
            target_settings.get("binder_chain", "B")]
        run_settings["cdr_lengths"] = fw["cdr_lengths"]
        run_settings["fw_lengths"] = fw["fw_lengths"]
        run_settings["cdr_positions"] = fw["cdr_positions"]

    # Initialize pre-set seeds for experiments if desired
    if run_settings["pregenerate_seeds"]:
        # Pre-generate seeds for reproducibility
        np.random.seed(1)
        run_seeds = [
            np.random.randint(2**32 - 1)
            for _ in range(run_settings["max_trajectories"])
        ]
    else:
        # Use a random initial seed for this run
        init_seed = int(time.time_ns()) % (2**32 - 1)
        print(f"Initial seed: {init_seed}")
        np.random.seed(init_seed)

    start_time = time.time()
    failed_design = 0
    num_accepted = 0
    num_failed = 0

    # Time budget: see the module docstring.
    budget_s = float(os.environ.get("GERMINAL_MAX_RUNTIME_SECONDS", "0") or 0)
    clock_dir = str(io.layout.root)
    consumed_prior = read_consumed(clock_dir)
    clock_started_at = None  # None until this attempt's first hallucination has finished
    print(f"=== Germinal 1e1c1a5, time budget: {budget_s or 'none'} s; "
          f"consumed_prior={consumed_prior:.0f}s (remaining "
          f"{max(0.0, budget_s - consumed_prior):.0f}s); clock starts after initial model load ===")

    def _elapsed_this_attempt():
        return 0.0 if clock_started_at is None else time.time() - clock_started_at

    # =================================== Germinal hallucination loop
    for i in range(run_settings["max_trajectories"]):
        # save the time used so far
        write_consumed(clock_dir, consumed_prior + _elapsed_this_attempt())
        # stop here once the budget is used
        if budget_exhausted(consumed_prior, _elapsed_this_attempt(), budget_s):
            print(f"GPU-time budget reached after {i} trajectories "
                  f"(consumed {consumed_prior + _elapsed_this_attempt():.0f}s/{budget_s:.0f}s); "
                  f"stopping cleanly.")
            break

        # Check termination conditions
        terminate, reason = io.check_termination_conditions(
            run_settings, n_trajectories=i
        )
        if terminate:
            print(reason)
            break

        # set seed for trajectory
        trajectory_start_time = time.time()
        if run_settings["pregenerate_seeds"]:
            seed = run_seeds[i]
        else:
            seed = int(np.random.randint(0, 999999, size=1, dtype=int)[0])

        # one framework per trajectory, chosen by a generator seeded with the trajectory's seed
        current_framework = None
        if frameworks:
            fw = frameworks[int(np.random.default_rng(seed).integers(len(frameworks)))]
            _apply_framework(fw)
            current_framework = fw["name"]

        # Unique design name
        design_name = f"{target_settings['target_name']}_{run_settings['type']}_s{seed}"

        if io.check_existing_seed(seed):
            print(f"Trajectory {i} with seed {seed} already exists. Trying new seed.")
            continue

        trajectory = Trajectory(
            design_name,
            run_settings["experiment_name"],
            ",".join(map(str, run_settings["cdr_lengths"])),
            target_settings["target_hotspots"],
        )
        trajectory.set_save_location("trajectories")

        print(f"\nStarting trajectory {i + 1}: {design_name}")

        # Germinal design function
        design_output = germinal_design(
            design_name, run_settings, target_settings, io, seed
        )

        # the clock starts once the first hallucination of this attempt has finished
        if clock_started_at is None:
            clock_started_at = time.time()
            print(f"=== budget clock started; "
                  f"consumed_prior={consumed_prior:.0f}s ===")

        # retrieve hallucination status
        trajectory_metrics_last = utils.copy_dict(design_output.aux["log"])  # final log
        hallucination_success = trajectory_metrics_last.get("terminate", "") == ""
        # if hallucination failed, continue to next trajectory
        if not hallucination_success:
            trajectory_time = utils.get_clean_time(time.time(), trajectory_start_time)
            print(f"Trajectory took: {trajectory_time}\n")
            failed_design += 1
            num_failed += 1
            continue

        # retrieve hallucination metrics
        trajectory_metrics = utils.copy_dict(design_output._tmp["best"]["log"])
        trajectory.update_trajectory_metrics(trajectory_metrics)
        trajectory_sequence = design_output._tmp["best"]["seq"]
        target_len = design_output._target_len
        trajectory_pdb_af = str(
            io.layout.trajectories / f"structures/{design_name}.pdb"
        )
        trajectory.update_other_metrics(
            {
                "trajectory_pdb_af": trajectory_pdb_af,
                "trajectory_sequence": trajectory_sequence,
                "target_len": target_len,
            }
        )
        trajectory.set_save_location("trajectories")
        # calculate time for trajectory
        trajectory_time = utils.get_clean_time(time.time(), trajectory_start_time)
        print(f"Trajectory took: {trajectory_time}\n")

        # Offload AbLang from GPU before structure prediction — frees PyTorch CUDA memory
        # for AF3/Protenix. prep_inputs() reloads it at the start of the next trajectory.
        if hasattr(design_output, 'ablm_model') and design_output.ablm_model is not None:
            design_output.ablm_model = None
            torch.cuda.empty_cache()

        # ====================================================================================
        # First filter check - cofold and check basic structural filters
        # ====================================================================================
        select_mode = run_settings.get("af3_structure_select_mode", "best")
        multi_relax = run_settings.get("multi_relax", False)

        print("Running initial cofolding filters")
        filter_metrics, filter_results, pass_initial_filters, final_struct, _ = (
            filter_utils.run_filters(
                trajectory,
                run_settings,
                target_settings,
                initial_filters,
                io,
                trajectory_sequence,
                trajectory_pdb_af,
                target_len,
                select_mode=select_mode,
                af3_seed_size=3,  # fixed for initial filters — not user-configurable
            )
        )

        utils.clear_memory(clear_jax=False)
        if not pass_initial_filters:
            # save trajectory as not passing initial cofolding filters
            print("Trajectory not passing initial cofolding filters, skipping to next trajectory")
            complete_filter_data = {**filter_metrics, **filter_results}
            trajectory.update_filtering_metrics(complete_filter_data)
            trajectory.set_final_struct(final_struct)
            trajectory.update_other_metrics(
                {
                    "design_time": utils.get_clean_time(
                        time.time(), trajectory_start_time
                    ),
                }
            )
            trajectory.set_save_location("trajectories")
            io.save_trajectory(trajectory)
            num_failed += 1
            continue

        # ====================================================================================
        # AbMPNN redesign
        # ====================================================================================
        print("\nStarting AbMPNN redesign...\n")
        abmpnn_sequences, abmpnn_success = redesign.run_abmpnn_redesign_pipeline(
            trajectory_pdb_af=trajectory_pdb_af,
            run_settings=run_settings,
            atom_distance_cutoff=run_settings["atom_distance_cutoff"],
        )

        if not abmpnn_success:
            print("MPNN redesign failed, skipping to next trajectory")
            continue

        # ====================================================================================
        # Final filter check - run filters on MPNN redesigned sequences
        # ====================================================================================

        # Process MPNN redesigned sequences
        if len(abmpnn_sequences) > 0:
            for j, abmpnn_sequence in enumerate(abmpnn_sequences):
                mpnn_trajectory = trajectory.copy()
                mpnn_trajectory.rename(f"{design_name}_abmpnn_{j + 1}")

                # run final set of filters on AbMPNN redesigned sequences
                print("Running final filters on AbMPNN redesigned sequences")
                filter_metrics, filter_results, accepted, final_struct, _ = (
                    filter_utils.run_filters(
                        mpnn_trajectory,
                        run_settings,
                        target_settings,
                        final_filters,
                        io,
                        abmpnn_sequence["seq"],
                        trajectory_pdb_af,
                        target_len,
                        multi_relax=multi_relax,
                        select_mode=select_mode,
                        af3_seed_size=run_settings.get("num_af3_seed", 5),
                    )
                )
                # save trajectory
                design_time = utils.get_clean_time(time.time(), trajectory_start_time)
                complete_filter_data = {**filter_metrics, **filter_results}
                mpnn_trajectory.update_filtering_metrics(complete_filter_data)
                mpnn_trajectory.set_final_struct(final_struct)
                mpnn_trajectory.update_other_metrics(
                    {
                        "trajectory_sequence": abmpnn_sequence["seq"],
                        "design_time": design_time,
                        "abmpnn_score": abmpnn_sequence["score"],
                        "abmpnn_seqid": abmpnn_sequence["seqid"],
                        # the framework this trajectory was designed on
                        "framework": current_framework,
                        # this worker's time used when the design was written
                        "cumulative_gpu_seconds": round(consumed_prior + _elapsed_this_attempt(), 1),
                    }
                )
                mpnn_trajectory.set_save_location(
                    "accepted" if accepted else "redesign_candidates"
                )
                io.save_trajectory(mpnn_trajectory)
                if accepted:
                    print(f"========================================")
                    print(f"Design {mpnn_trajectory.design_name} accepted!")
                    print(f"========================================")
                    num_accepted += 1
                else:
                    num_failed += 1
                utils.clear_memory(clear_jax=False)

    # save the final time used
    write_consumed(clock_dir, consumed_prior + _elapsed_this_attempt())

    # print and save final run summary
    total_runtime = utils.get_clean_time(time.time(), start_time)
    run_summary = f"Finished all designs after {i + 1} attempted trajectories.\n" \
                  f"{failed_design} designs failed initial Germinal design.\n" \
                  f"{num_failed} designs failed filters and were rejected.\n" \
                  f"{num_accepted} designs passed all filters and were accepted.\n" \
                  f"Elapsed: {total_runtime}."
    print(run_summary)
    with open(str(io.layout.root / "run_summary.txt"), "w") as f:
        f.write(run_summary)


if __name__ == "__main__":
    main()
