# C3.4: View a verified Native GRE 2D offline reconstruction

C3.4 adds a read-only entry point in MRI4ALL Study Viewer for a Native GRE 2D
MRpro result stored below `mri4all_paths.DATA/native_offline`.

The UI reuses the existing `ViewerWidget.view_data(..., "image", ...)` path and
its `.npy` magnitude-image loader. It does not create a ScanTask, write to
`DATA_COMPLETE`, enqueue work, modify the MRD, or authorize acquisition or
hardware. This avoids representing an offline KomaMRI CPU simulation as a
scanner acquisition.

Before display, `verify_native_gre2d_result` checks:
- C3.3 report status/profile and offline-only acquisition/hardware flags;
- hashes and numerical validity of complex image, magnitude image and preview;
- C1 bundle ID and execution SHA;
- C3.1 acquisition report and reference-label hashes;
- C3.2 MRD report, MRD bytes and provenance links.

Open **Study Viewer -> Open offline** and select the session's
`c33_native_gre2d_mrpro/reconstruction.json`. The report must remain within
`DATA/native_offline`; symlinks and mismatched provenance are rejected.

This is display-only integration. Native result persistence in ScanTask,
formal reconstruction queue admission, DICOM export, patient geometry and
hardware execution remain out of scope.
