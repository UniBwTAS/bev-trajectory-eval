# SPDX-FileCopyrightText: 2026 Martin Frauendorfer
#
# SPDX-License-Identifier: Apache-2.0

import pickle

det_count = 0
seg_count = 0

path_start = f"data"


def save_and_transform_object_detection_data(det_bboxes, det_classes, det_labels):
    """
    To save BEVFusion object detection data for the trajectory_evaluation.py script this function needs to be placed
    in front of the visualize_lidar function in the visualize.py file in the BEVFusion source code.
    GitHub link to the line in the visualize.py file of the BEVFusion project:
        https://github.com/mit-han-lab/bevfusion/blob/326653dc06e0938edf1aae7d01efcd158ba83de5/tools/visualize.py#L147

    function parameters:
        det_bboxes=bboxes
        det_classes=cfg.object_classes
        det_labels=labels

    This will create object detection data in the data folder that can be read by the trajectory_evaluation.py script.
     """
    if det_bboxes is None or det_classes is None or det_labels is None:
        pass
    else:
        global det_count

        det_bboxes.flip()
        bboxes_new = det_bboxes.corners[:, [0, 3, 7, 4, 0], :2]
        det_vis_data = {'det_bboxes': bboxes_new, 'det_classes': det_classes, 'det_labels': det_labels}

        print(f"\nsaving det_vis_data {det_count}")
        with open(f"{path_start}/det_vis_data_count_{det_count}.pkl", "wb") as pickle_file:
            pickle.dump(det_vis_data, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"saved det_vis_data {det_count}")
        det_count = det_count + 1


def save_map_segmentation_data(seg_masks, seg_classes):
    """
    To save BEVFusion map segmentation data for the trajectory_evaluation.py script this function needs to be placed
    in front of the visualize_map function in the visualize.py file in the BEVFusion source code.
    GitHub link to the line in the visualize.py file of the BEVFusion project:
        https://github.com/mit-han-lab/bevfusion/blob/326653dc06e0938edf1aae7d01efcd158ba83de5/tools/visualize.py#L158

    function parameters:
        seg_masks=masks
        seg_classes=cfg.map_classes

    This will create map segmentation data in the data folder that can be read by the trajectory_evaluation.py script.
     """

    if seg_masks is None or seg_classes is None:
        pass
    else:
        global seg_count

        seg_vis_data = {'seg_masks': seg_masks, 'seg_classes': seg_classes}

        print(f"\nsaving seg_vis_data {seg_count}")
        with open(f"{path_start}/seg_vis_data_count_{seg_count}.pkl", "wb") as pickle_file:
            pickle.dump(seg_vis_data, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"saved seg_vis_data {seg_count}")
        seg_count = seg_count + 1







