# Native scan drafts (C2.1)

## Examination workflow

1. Open a test exam. In the lower-left Add Scan menu, select **Pulseq / Native library...**.
2. Add a Native generator to the library if it is not already registered, or import an eligible External Pulseq template.
3. Select the template row for its default parameters, or select a saved protocol row for its saved parameters. A reusable preset is optional.
4. Click **Add Native draft** for Native (or **Insert to queue** for External). The worker compiles and validates a fresh archive before the examination controller creates a task. No manual export is necessary.
5. The Native task appears in the existing scan list. Selecting it shows read-only canonical parameters and validation in the existing SEQUENCE tab. The subsequent phase will embed an editable typed form and commit independently recompiled revisions. Do not edit scan.json directly.

## Task contract and admission

Native uses the existing imported_pulseq dispatch sentinel with `ScanTask.native_bundle` identifying the template, protocol, full bundle hash, generator and provider version. `pulseq` remains null: the legacy single-file execution identity must not be fabricated for a chain. The task is created in the existing acquisition queue directory, with its complete C1 archive under `seq/`, but without a PREPARED marker. `read_native_draft` verifies the archive and task linkage independently of the library. It is not a scanner authorization check. Native requests cannot pass `read_imported_snapshot`, explicit Koma/MaRCoS scheduling, the generic PREPARED setter or the legacy acquisition/reconstruction dispatch guards. Legacy External and FID archive formats and their admission rules stay unchanged. Native FID-style hardware or other calibration capability is not introduced here.

`prepare_draft(library, template_id, protocol_id, destination)` accepts `None` for a template-default request. No hidden persistent library preset is created. The archived protocol identity represents the independent request. `prepare_native_request_bundle` reuses the C1 staging and verification code. Saved presets remain read-only during draft creation. Draft duplication copies and revalidates the full archive rather than regenerating or silently choosing the first chain member.

The queue folder is application-owned data, not a user export. Test logs and manual exports may be kept under `~/MRI_Share/`; internal staging is temporary and is cleaned automatically. No acquisition service should be started for this test.

## Boundaries

C2.1 supports draft insertion and read-only Native task inspection. In-place task parameter editing and atomic revision of the Bundle/task JSON are separate work. There is no Native Koma, reconstruction, hardware scheduling, or new scanner safety approval. No old sequences are removed. Tests use synthetic data for control-path checks, and an installed-provider GRE integration test checks the actual Native archive.
