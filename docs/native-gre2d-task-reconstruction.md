# C3.5: Native GRE 2D through the existing ScanTask and Recon Queue

C3.5 connects the already verified Native GRE 2D CPU raw acquisition to the
existing MRI4ALL reconstruction lifecycle. It does not create a second task
system, queue, MRD writer, MRpro implementation or Viewer.

## User flow

1. A Native GRE 2D draft is created through the existing Native Protocol GUI.
2. The user explicitly requests the existing KomaMRI CPU raw-only acquisition.
3. The acquisition service verifies the bundle and publishes raw ADC in the
   existing task's `rawdata/`, then moves the task to `DATA_COMPLETE` with
   `native_bundle.status == acquired_raw_only`.
4. In Study Viewer, select that completed scan and choose **Reconstruct**.
   Only completed Native raw-only tasks with matching bundle/acquisition
   identity are eligible. Archived tasks and other sequence types are not.
5. The task is moved (not copied) to the existing `DATA_QUEUE_RECON`.
6. The existing reconstruction service dispatches the Native task to C3.2
   `prepare_native_mrd` and C3.3 `reconstruct_native_gre2d`.
7. On success, the same ScanTask returns to `DATA_COMPLETE` with an ordinary
   `ResultItem(type="image")` pointing to the MRpro magnitude image.
8. Reopen Study Viewer or the active Examination result list to view it through
   the existing `ViewerWidget`.

## Task storage

```text
DATA_COMPLETE/<exam>#scan_N/
├── scan.json
├── seq/                         # immutable Native bundle
├── rawdata/                     # immutable C3.1 raw cache
└── other/
    ├── native_mrd/              # C3.2 ISMRMRD + report + labels
    └── native_gre2d_mrpro/      # C3.3 complex/magnitude image + report
```

The task is moved through the existing `DATA_QUEUE_RECON` and `DATA_RECON`
directories. The C1 bundle and C3.1 raw data are never regenerated or modified.

## State and failure handling

Native task status gains `recon_queued`, `recon_running`, `reconstructed` and
`recon_failed`. Scheduling is explicit and protected by the existing task
`LOCK`; it validates the archived bundle and the C3.1 acquisition identity
before moving the task. The reconstruction service repeats full C3.1 cache,
C3.2 MRD and C3.3 provenance validation.

On failure, the task is moved to the existing `DATA_FAILURE`, its raw data and
bundle remain intact, and `scan.json` records the failure reason. A partially
completed C3.2 output may remain for diagnosis. This initial stage does not
provide automatic retry.

## Safety boundary

This is KomaMRI CPU simulation and offline MRpro reconstruction only. The
workflow does not authorize or access T510 hardware, does not create DICOM,
does not claim patient geometry, and does not change Imported Pulseq scheduling.
No Native task is automatically reconstructed after acquisition; the user
must explicitly request it in Study Viewer.
