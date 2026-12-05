"""Display one validated Localizer reference group in the existing examination UI."""
from common.localizer_reference import read_completed_localizer_reference


def clear_imported_reference(examination):
    """Never retain a partly replaced or cross-exam native reference."""
    if getattr(examination,'_imported_localizer_reference',None) is None:
        return
    examination._imported_localizer_reference = None
    for viewer in (examination.viewer1,examination.viewer2,examination.viewer3):
        viewer.clear_planning_context()
        viewer.clear_reconstruction_overlay_context()
        viewer.view_data('', 'empty', None)
    examination.planning3d.clear_planning_context()


def show_imported_reference(examination, folder, scan_task, *, completed_root, exam_id):
    # Resolve and verify ALL data first. A bad new source must not change
    # the existing display, including legacy planning state.
    reference = read_completed_localizer_reference(folder,scan_task,
                                    completed_root=completed_root,exam_id=exam_id)
    examination._imported_localizer_reference = None
    # No legacy FOV or Shim planning on the acquired native reference.
    examination.planning_scan_path = None
    examination._active_gre_task = None
    examination._gre_planning_state = None
    examination._next_localizer_scene = None
    examination.applyPlanningButton.setEnabled(False)
    viewers = (examination.viewer1,examination.viewer2,examination.viewer3)
    try:
        for viewer,plane in zip(viewers,reference.planes):
            viewer.load_imported_localizer_plane(plane,reference.reference_fov_m,scan_task)
        examination.planning3d.set_planning_context(None,reference.reference_fov_m,show_fov=False)
        examination.planning3d.set_localizer_images([
            (plane.name,plane.image,plane.geometry) for plane in reference.planes])
        examination.set3Viewers()
    except Exception:
        # Avoid displaying a mixed set if Qt/OpenGL fails during loading.
        for viewer in viewers:
            viewer.clear_planning_context()
            viewer.clear_reconstruction_overlay_context()
            viewer.view_data('', 'empty', None)
        examination.planning3d.clear_planning_context()
        raise
    examination._imported_localizer_reference = reference
    return reference
