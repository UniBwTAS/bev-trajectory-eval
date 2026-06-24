# SPDX-FileCopyrightText: 2026 Martin Frauendorfer
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import copy
import math
import os
import pickle
from operator import itemgetter

import cv2
import numpy as np

"""FUNCTIONS RELATED TO: saving and loading from file storage"""

def open_pickle_map_segmentation_data(pickle_path):
    """Given the path of the segmentation data pickle file, this functions opens pickle file and returns the segmentation data. """
    with open(pickle_path, "rb") as pickle_file:
        print("loading segmentation pickle file")
        return pickle.load(pickle_file)


def open_pickle_object_detection_data(pickle_path):
    """Given the path of the object detection data pickle file, this functions opens pickle file and returns the object detection pickle file. """
    with open(pickle_path, "rb") as pickle_file:
        print("loading detection pickle file")
        return pickle.load(pickle_file)


def save_state(save_path, ego, target_location, trajectory_list):
    """Saves the ego, target_location and trajectory_list into a pickle file at the specified file path"""
    with open(save_path, "wb") as pickle_file:
        print("saving trajectory pickle file")
        save_container = (ego, target_location, trajectory_list)
        pickle.dump(save_container, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)


def load_state(save_path):
    """Loads and returns the ego, target_location and trajectory_list from the pickle file in at the specified file path"""
    with open(save_path, "rb") as pickle_file:
        save_container = pickle.load(pickle_file)
        print("loading trajectory pickle file")
    ego = save_container[0]
    target_location = save_container[1]
    trajectory_list = save_container[2]
    return ego, target_location, trajectory_list


def save_overview_txt_file(fpath, scene_number, ego, target_location, trajectory_list):
    """Saves the overview text file at the specified file path"""
    text_path = ''.join([fpath, "_overview_text_file", ".txt"])
    with open(text_path, "w") as txt_file:
        print("saving overview txt file")
        text_bits = [f"Scene number: {scene_number}\n",
                     f"{ego['name']} starting position: x: {ego['x']}, y: {ego['y']}, angle: {ego['angle']}, center: {get_center_of_bev_object(ego)}\n"]
        if target_location is not None:
            text_bits.append(f"{target_location['name']} position: x: {target_location['x']}, y: {target_location['y']}\n\n")
        else: text_bits.append(f" No target location specified \n\n")
        for i, trajectory in enumerate(trajectory_list):
            text_bits.append(f"trajectory: {i+1}\n")
            for k,v in trajectory.items():
                text_bits.append(f"    {k}: {v}\n")
            text_bits.append("\n")
        text = ''.join(text_bits)
        print(text)
        txt_file.write(text)



"""FUNCTIONS RELATED TO: setup of BEV objects and map segmentation matrix from data"""

def setup_map_segmentation_matrix(map_segmentation_data):
    """Given the map segmentation data it produces and returns the map_segmentation_matrix described in the thesis.
    Note: This logic mimics the implementation of the visualize_map function in the BEVFusion project:
    GitHub link: https://github.com/mit-han-lab/bevfusion/blob/326653dc06e0938edf1aae7d01efcd158ba83de5/mmdet3d/core/utils/visualize.py#L165
    """
    seg_masks = map_segmentation_data['seg_masks']
    seg_classes = map_segmentation_data['seg_classes']
    for k, name in enumerate(seg_classes):
        seg_masks[k] = np.rot90(seg_masks[k])

    map_segmentation_square = np.zeros((*seg_masks.shape[-2:], 3), dtype=np.uint8)
    map_segmentation_square[:] = background
    for k, name in enumerate(seg_classes):
        if name in MAP_PALETTE:
            map_segmentation_square[seg_masks[k], :] = MAP_PALETTE[name]
    return map_segmentation_square


def setup_bev_objects(object_detection_data):
    """Given the object detection data it sets up and returns the detected objects, ego at the default position
    in the middle of the visualization, and an empty target_location.
    Note: The implementation of the x-coordinates and y-coordinates in two separate structures mimics the implementation within the BEVFusion project."""
    bboxes_2d = object_detection_data['det_bboxes']
    object_detection_classes = object_detection_data['det_classes']
    object_detection_labels = object_detection_data['det_labels']

    bev_object_list = []
    x_offset = 100
    y_offset = 100
    bbox_scale = 2

    x_ego_coordinates = [98, 98, 102, 102, 98]
    y_ego_coordinates = [96, 104, 104, 96, 96]
    ego = {'name': "EGO", 'x': x_ego_coordinates, 'y': y_ego_coordinates, 'angle': 0, 'ego_score': 0}
    target_location = None

    bbox_count = len(bboxes_2d)
    print(f'Amount of Objects: {bbox_count}')
    if bboxes_2d is not None:
        for i in range(bbox_count):
            object_class_name = object_detection_classes[object_detection_labels[i]]
            x_bev_coordinates = bboxes_2d[i, :, 0].tolist()
            x_bev_coordinates = np.multiply(x_bev_coordinates, bbox_scale)
            x_bev_coordinates = np.add(x_bev_coordinates, x_offset)
            y_bev_coordinates = bboxes_2d[i, :, 1].tolist()
            y_bev_coordinates = np.multiply(y_bev_coordinates, bbox_scale)
            y_bev_coordinates = np.add(y_bev_coordinates, y_offset)
            bev_object_list.append({'name': object_class_name, 'x': x_bev_coordinates.astype(int), 'y': y_bev_coordinates.astype(int)})
    return bev_object_list, ego, target_location



"""FUNCTIONS RELATED TO: basic operations, BEV object manipulation and movement"""

def euclidean_distance(x1, y1, x2, y2):
    """Calculates and returns the euclidian distance between the x1, y1 coordinate and x2, y2 coordinate.
    Note: Calculation based on https://en.wikipedia.org/wiki/Euclidean_distance#Two_dimensions """
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def get_distance_between_bev_object_centers(object_one, object_two):
    """Given two BEV objects returns the distance between their centers."""
    center1 = get_center_of_bev_object(object_one)
    center2 = get_center_of_bev_object(object_two)
    return euclidean_distance(center1[0], center1[1], center2[0], center2[1])


def get_center_of_bev_object(passed_bev_object):
    """Given a BEV object, calculates and returns the center coordinate
    The center coordinate is calculated via averaging the coordinate values of the four edges of the BEV object.
    """
    x_list = passed_bev_object["x"]
    y_list = passed_bev_object["y"]
    x_average = np.average(x_list[:-1])
    y_average = np.average(y_list[:-1])
    return round(x_average), round(y_average)


def move_object(bev_object, movement_number):
    """Given a BEV object and a movement number, changes the coordinate values in accordance with the movement number
    and returns the 'moved' BEV object."""
    angle = num_pad_input_into_angle(movement_number)
    rotate_bev_object(bev_object, angle)
    move_bev_object_into_angle_direction(bev_object, angle)
    return bev_object


def rotate_bev_object(bev_object, new_angle):
    """ Given a BEV object and the desired angle, changes the direction the BEV object is facing by rotating the edges
    around its center coordinate. Directly changes the coordinates of the passed object. Does not return the object.
    Note: rotation calculation based on https://en.wikipedia.org/wiki/Rotation_matrix - In two dimensions"""
    current_angle = bev_object["angle"]
    angle_adjustment = new_angle - current_angle
    bev_object["angle"] = new_angle
    theta = math.radians(angle_adjustment)
    amount_of_coordinates = len(bev_object["x"])
    center_x, center_y = get_center_of_bev_object(bev_object)
    if angle_adjustment != 0:
        for i in range(0,amount_of_coordinates):
            x_adjusted_to_origin = bev_object["x"][i] - center_x
            y_adjusted_to_origin = bev_object["y"][i] - center_y
            x_rotated = round((center_x + x_adjusted_to_origin * math.cos(theta) - y_adjusted_to_origin * math.sin(theta)))
            y_rotated = round((center_y + x_adjusted_to_origin * math.sin(theta) + y_adjusted_to_origin * math.cos(theta)))
            bev_object["x"][i] = x_rotated
            bev_object["y"][i] = y_rotated


def move_bev_object_into_angle_direction(bev_object, new_angle):
    """Changes the coordinate values of the passed bev_object in accordance with the movement number.
     Enables the functionality of the move_object function."""
    theta = math.radians(new_angle-90)
    x_movement = round(math.cos(theta)) * move_unit
    y_movement = round(math.sin(theta)) * move_unit
    bev_object["x"] = np.add(bev_object["x"], x_movement)
    bev_object["y"] = np.add(bev_object["y"], y_movement)


def get_movement_values_by_angle(angle):
    """ Calculates and returns the change in x-coordinate and y-coordinate values that correspond to the movement
    represented by the passed angle."""
    theta = math.radians(angle-90)
    x_movement = round(math.cos(theta)) * move_unit
    y_movement = round(math.sin(theta)) * move_unit
    return x_movement, y_movement


def move_coordinate_into_angle_direction(point, angle):
    """ Returns the updated x-coordinates and y-coordinates of the passed point given the movement represented by the
    passed angle."""
    theta = math.radians(angle-90)
    x_movement = round(math.cos(theta)) * move_unit
    y_movement = round(math.sin(theta)) * move_unit
    return point[0] + x_movement, point[1] + y_movement


def num_pad_input_into_angle(num_pad_movement_number):
    """Assuming north/upwards is a zero-degree angle - given a number from the num pad (except 5) returns the angle value
    of the direction/movement represented by the number. Illustration of the logic is featured in Figure 4.1. of the
    thesis"""
    angle = None
    if num_pad_movement_number == 2:
        angle = 180
    if num_pad_movement_number == 8:
        angle = 0
    if num_pad_movement_number == 4:
        angle = 270
    if num_pad_movement_number == 6:
        angle = 90
    if num_pad_movement_number == 1:
        angle = 225
    if num_pad_movement_number == 3:
        angle = 135
    if num_pad_movement_number == 7:
        angle = 315
    if num_pad_movement_number == 9:
        angle = 45
    return angle


def move_bev_object_to_coordinate(bev_object, x_coordinate, y_coordinate):
    """ Directly changes the coordinates of the passed ego or trajectory_location given the x-coordinate and
    y-coordinate of the new center."""
    new_x = []
    new_y = []
    if bev_object["name"] == "EGO":
        new_x = [x_coordinate-2, x_coordinate-2, x_coordinate+2, x_coordinate+2, x_coordinate-2]
        new_y = [y_coordinate-4, y_coordinate+4, y_coordinate+4, y_coordinate-4, y_coordinate-4]
    if bev_object["name"] == "target_location":
        new_x = [x_coordinate, x_coordinate, x_coordinate, x_coordinate, x_coordinate]
        new_y = [y_coordinate, y_coordinate, y_coordinate, y_coordinate, y_coordinate]
    bev_object["x"] = new_x
    bev_object["y"] = new_y
    bev_object["angle"] = 0


"""FUNCTIONS RELATED TO: keyboard inputs"""

def scene_selection_keyboard_input(flags):
    """During the trajectory_evaluation script:
    When executed allows the user to select a scene input. The scenes have to be generated via BEVFusion with the functions and changes in save_bevfusion_data.py """
    keyboard_input = str.upper(input("Scene selection input e.g.: \n    '0' - loads scene 0 \n    'load 40' - loads previously saved ego, target, trajectory_list for scene 40. \n    '' - no input to confirm / continue.\n    exit - to close/exit the script execution\n"))
    count_input = 0
    if keyboard_input[:4] == "LOAD" and keyboard_input.split()[1].isdigit():
        count_input = int(keyboard_input.split()[1])
        flags["target_location_input_active"] = False
        flags["ego_positioning_input_active"] = False
        flags["load_state_active"] = True
        flags["scene_selection_input_active"] = False
    if keyboard_input.isdigit():
        count_input = int(keyboard_input)
        flags["scene_selection_input_active"] = False
    if keyboard_input == "EXIT":
        flags["exit_flag"] = True
    if len(keyboard_input) == 0:
        count_input = 0
        flags["scene_selection_input_active"] = False
    return count_input, flags


def ego_position_keyboard_input(ego, flags):
    """During the trajectory_evaluation script:
    When executed allows the user to place/move the EGO."""
    flags["ego_positioning_input_active"] = True
    keyboard_input_upped = str.upper(input("EGO position input e.g.:\n    '50 100' places ego at x-coordinate 50 and y-coordinate 100 \n    '666' - moves EGO right for three steps (numbers 1-9 from the numpad allow movement) \n    '' - no input to confirm / continue. \n    'exit' - to close/exit the script execution\n"))
    if len(keyboard_input_upped.split()) == 2 and keyboard_input_upped[0].isdigit() and keyboard_input_upped[1].isdigit():
        coordinates = keyboard_input_upped.split()
        x = int(coordinates[0])
        y = int(coordinates[1])
        move_bev_object_to_coordinate(ego, x, y)
    if keyboard_input_upped.isdigit():
        for i in range(0,len(keyboard_input_upped)):
            movement_num = int(keyboard_input_upped[i])
            ego = move_object(ego, int(movement_num))
    if len(keyboard_input_upped) == 0:
        flags["ego_positioning_input_active"] = False
    if keyboard_input_upped == "EXIT":
        flags["exit_flag"] = True
    return ego, flags


def target_location_keyboard_input(target_location, flags):
    """During the trajectory_evaluation script:
        When executed allows the user to place/move the target_location."""
    flags["target_location_input_active"] = True
    keyboard_input_upped = str.upper(input("Optional target_location input e.g.:\n    '25 50' places the target_location at x-coordinate 25 and y-coordinate 50 \n    '777' - moves the target_location diagonally up/left for three steps (numbers 1-9 from the numpad allow movement) \n    '' - no input to confirm / continue. \n    'exit' - to close/exit the script execution\n"))
    if len(keyboard_input_upped.split()) == 2 and keyboard_input_upped[0].isdigit() and keyboard_input_upped[1].isdigit():
        coordinates = keyboard_input_upped.split()
        x = int(coordinates[0])
        y = int(coordinates[1])
        if target_location is None:
            target_location = {'name': "target_location", 'x': None, 'y': None, 'angle': 0}
        move_bev_object_to_coordinate(target_location, x, y)
    if keyboard_input_upped.isdigit():
        if target_location is None:
            target_location = {'name': "target_location", 'x': [100, 100, 100, 100, 100], 'y': [50, 50, 50, 50, 50], 'angle': 0}
        for i in range(0,len(keyboard_input_upped)):
            movement_num = int(keyboard_input_upped[i])
            target_location = move_object(target_location, int(movement_num))
    if len(keyboard_input_upped) == 0:
        flags["target_location_input_active"] = False
    if keyboard_input_upped == "EXIT":
        flags["exit_flag"] = True
    return target_location, flags


def create_trajectory_keyboard_input(ego, ego_dummy, target_location, trajectory_list, flags, save_path):
    """During the trajectory_evaluation script:
        When executed allows the user to input different EGO trajectories."""
    traj_keyboard_input = input("Trajectory input e.g.:\n    '8686' - starts drawing the trajectory up, right, up, right (numbers 1-9 from the numpad allow drawing the trajectory) \n    'new' - adds another trajectory starting from the EGO; \n    'save' - saves ego, target_location and trajectory_list in a scene specific pickle file that can be loaded during scene selection. \n    '' - no input to confirm / continue.\n    'exit' - to close/exit the script execution\n")
    if traj_keyboard_input.isdigit():
        if flags["create_new_trajectory_flag"]:
            ego_dummy = copy.deepcopy(ego)
            current_center = get_center_of_bev_object(ego_dummy)
            trajectory_movements = []
            traj_centers = [current_center]
            current_trajectory = {"ranking": None, "trajectory_score": None, "trajectory_end_distance_to_target": None,
                                  "distance_traveled": None, "movements": trajectory_movements, "centers": traj_centers}
            trajectory_list.append(current_trajectory)
            flags["create_new_trajectory_flag"] = False
        else:
            current_trajectory = trajectory_list[-1]
            trajectory_movements = current_trajectory["movements"]
            traj_centers = current_trajectory["centers"]
            current_center = traj_centers[-1]

        for i in range(0, len(traj_keyboard_input)):
            input_lit = traj_keyboard_input[i]
            movement_number = int(input_lit)
            trajectory_movements.append(movement_number)
            angle = num_pad_input_into_angle(movement_number)
            ego_dummy = move_object(ego_dummy, movement_number)
            if angle is not None:
                current_center = move_coordinate_into_angle_direction(current_center, angle)
                traj_centers.append(current_center)

    if traj_keyboard_input.upper() == "NEW":
        flags["create_new_trajectory_flag"] = True
    if len(traj_keyboard_input) == 0:
        flags["ego_trajectory_input_active"] = False
    if traj_keyboard_input.upper() == "SAVE":
        save_state(save_path, ego, target_location, trajectory_list)
    if traj_keyboard_input.upper() == "EXIT":
        flags["exit_flag"] = True
    return trajectory_list, ego_dummy, flags


"""FUNCTIONS RELATED TO: scoring and trajectory evaluation"""

def score_ego_position(bev_object_list, map_segmentation_matrix, ego, target_location, ego_name ="ego", print_enabled = False):
    """Scores the ego position and saves the associated score in the 'ego_score' key of the passed ego."""
    score = 0
    map_segmentation_tile_counts = get_segmentation_tile_counts_on_ego_position(map_segmentation_matrix, ego)
    total_number_of_detected_tiles = sum(map_segmentation_tile_counts.values())

    for segmentation_class, count in map_segmentation_tile_counts.items():
        if count > 0:
            if print_enabled:
                print(f' {segmentation_class}: {(count / total_number_of_detected_tiles) * 100:.2f}%')
            score = score + RATING_REF[segmentation_class] * (count / total_number_of_detected_tiles)

    if is_ego_overlapping_with_other_objects(ego, bev_object_list, print_enabled = print_enabled):
        score = score + collision_punishment

    ego["ego_score"] = score

    if target_location is not None:
        distance = get_distance_between_bev_object_centers(ego, target_location)
    else:
        distance = "n/a - No target location defined."
    if print_enabled:
        print(f"  {ego_name} score {ego['ego_score']}")
        print(f"  Distance to target: {distance}\n")


def trajectory_evaluation(bev_object_list, map_segmentation_matrix, ego, target_location, trajectory_list):
    """Calculates and fills the values for 'trajectory_score', 'trajectory_end_distance_to_target', and 'distance_traveled' keys of the passed trajectories in the trajectory_list. """
    for trajectory_i, trajectory in enumerate(trajectory_list):
        trajectory_decision_copy = copy.deepcopy(trajectory["movements"])
        ego_copy = copy.deepcopy(ego)
        cumulative_score = ego_copy["ego_score"]
        while len(trajectory_decision_copy) > 0:
            movement_number = trajectory_decision_copy.pop(0)
            ego_copy = move_object(ego_copy, movement_number)
            score_ego_position(bev_object_list, map_segmentation_matrix, ego_copy, target_location, print_enabled = False)
            cumulative_score = cumulative_score + ego_copy["ego_score"]
        trajectory["trajectory_score"] = cumulative_score

        trajectory_end_pos = trajectory["centers"][-1]
        if target_location is not None:
            trajectory_end_distance_to_target = euclidean_distance(target_location["x"][0], target_location["y"][0], trajectory_end_pos[0], trajectory_end_pos[1])
            trajectory["trajectory_end_distance_to_target"] = trajectory_end_distance_to_target
        else:
            trajectory["trajectory_end_distance_to_target"] = None

        distance_traveled = 0
        for movement_number in trajectory["movements"]:
            if movement_number != 5:
                if movement_number % 2 != 0: # uneven movement number => diagonal movement
                    distance_traveled = distance_traveled + math.sqrt(2)
                else: # even movement number => straight movement
                    distance_traveled = distance_traveled + 1
        trajectory["distance_traveled"] = distance_traveled

    return trajectory_list


def get_bev_objects_around_center_point(bev_objects, center_point, scrutiny_radius):
    """Returns a list of bev_objects that are within the scrutiny radius of the specified center point."""
    bev_objects_near_center_point = []
    for other_bev_object in bev_objects:
        potential_candidate = False
        if other_bev_object["name"] == "EGO" or other_bev_object["name"] == "target_location":
            continue
        for i in range(0,4):
            distance = euclidean_distance(other_bev_object["x"][i], other_bev_object["y"][i], center_point[0], center_point[1])
            if distance < scrutiny_radius:
                potential_candidate = True
        if potential_candidate:
            bev_objects_near_center_point.append(other_bev_object)
    return bev_objects_near_center_point


def get_all_bounding_box_coordinates_from_bev_objects(bev_object_list):
    """Returns a complete list of all the coordinates of the areas that are encompassed by the bounding boxes of all bev_objects in the bev_object_list."""
    pixel_coordinates = []
    for bev_object in bev_object_list:
        for i in range(0, 4):
            x_bbox_line_start = bev_object["x"][i]
            y_bbox_line_start = bev_object["y"][i]
            x_bbox_line_next = bev_object["x"][i + 1]
            y_bbox_line_next = bev_object["y"][i + 1]

            x_distance = x_bbox_line_next - x_bbox_line_start
            y_distance = y_bbox_line_next - y_bbox_line_start

            coordinate_count = round(max(abs(x_distance), abs(y_distance)))

            for k in range(0, coordinate_count):
                pixel_x_offset = round(x_distance * k / coordinate_count - 0.001)
                pixel_y_offset = round(y_distance * k / coordinate_count - 0.001)
                pixel_x = min(max(x_bbox_line_start + pixel_x_offset, 0),199)
                pixel_y = min(max(y_bbox_line_start + pixel_y_offset, 0),199)
                pixel_coordinates.append((pixel_x, pixel_y))
    return pixel_coordinates


def is_ego_overlapping_with_other_objects(ego, bev_object_list, print_enabled = False):
    """Returns True if ego is overlapping/colliding with any of the bev_objects in the bev_object_list.
    Returns False if ego is not overlapping/colliding with any of bev_objects in the bev_object_list."""
    ego_angle = ego["angle"]
    x_ego_front_left_corner = ego["x"][0]
    y_ego_front_left_corner = ego["y"][0]
    length = round(euclidean_distance(x_ego_front_left_corner, y_ego_front_left_corner, ego["x"][1], ego["y"][1])) + 1
    width = round(euclidean_distance(x_ego_front_left_corner, y_ego_front_left_corner, ego["x"][3], ego["y"][3])) + 1

    width_movement_adjustment_values = get_movement_values_by_angle(ego_angle + 90)
    length_movement_adjustment_values = get_movement_values_by_angle(ego_angle + 180)

    if ego_angle % 90 == 0:
        skewed_angle_offset = 0
        skewed_angle = False
    else:
        length = round(length * 0.71)
        width = round(width * 0.71)
        skewed_angle_offset = get_movement_values_by_angle(ego_angle + 135)
        skewed_angle = True

    center = get_center_of_bev_object(ego)
    scrutiny_radius = euclidean_distance(x_ego_front_left_corner, y_ego_front_left_corner, ego["x"][2], ego["y"][2])
    potential_bev_objects = get_bev_objects_around_center_point(bev_object_list, center, scrutiny_radius)
    pixel_coordinates_to_be_checked = get_all_bounding_box_coordinates_from_bev_objects(potential_bev_objects)

    detected = False
    for i in range(0, width):
        for j in range(0, length):
            current_pixel = x_ego_front_left_corner + width_movement_adjustment_values[0] * i + length_movement_adjustment_values[0] * j, y_ego_front_left_corner + width_movement_adjustment_values[1] * i + length_movement_adjustment_values[1] * j
            if current_pixel in pixel_coordinates_to_be_checked:
                detected = True
            if skewed_angle and (i < (width - 1) and j < (length - 1)):
                adjacent_pixel = current_pixel[0] + skewed_angle_offset[0] , current_pixel[1] + skewed_angle_offset[1]
                if adjacent_pixel in pixel_coordinates_to_be_checked:
                    detected = True

    if print_enabled and detected:
        print("\n\nCOLLISION DETECTED\n\n")
    return detected


def get_segmentation_tile_counts_on_ego_position(map_segmentation_square, ego):
    """Counts the amount of each segmentation class that is at the ego position/ ego bounding box.
    Returns a dictionary with the segmentation classes as keys and the count of the segmentation class as the respective value."""
    ego_angle = ego["angle"]
    x_ego_front_left_corner = ego["x"][0]
    y_ego_front_left_corner = ego["y"][0]
    length = round(euclidean_distance(x_ego_front_left_corner, y_ego_front_left_corner, ego["x"][1], ego["y"][1])) + 1
    width = round(euclidean_distance(x_ego_front_left_corner, y_ego_front_left_corner, ego["x"][3], ego["y"][3])) + 1

    width_movement_adjustment_values = get_movement_values_by_angle(ego_angle + 90)
    length_movement_adjustment_values = get_movement_values_by_angle(ego_angle + 180)

    pixel_colors_found = []

    if ego_angle % 90 == 0:
        skewed_angle_offset = 0
        skewed_angle = False
    else:
        length = round(length * 0.71)
        width = round(width * 0.71)
        skewed_angle_offset = get_movement_values_by_angle(ego_angle + 135)
        skewed_angle = True

    for i in range(0, width):
        for j in range(0, length):
            current_pixel = x_ego_front_left_corner + width_movement_adjustment_values[0] * i + length_movement_adjustment_values[0] * j, y_ego_front_left_corner + width_movement_adjustment_values[1] * i + length_movement_adjustment_values[1] * j
            pixel_colors_found.append(map_segmentation_square[current_pixel[1]][current_pixel[0]])
            if skewed_angle and (i < (width - 1) and j < (length - 1)):
                adjacent_pixel = current_pixel[0] + skewed_angle_offset[0] , current_pixel[1] + skewed_angle_offset[1]
                pixel_colors_found.append(map_segmentation_square[adjacent_pixel[1]][adjacent_pixel[0]])

    map_segmentation_tile_counts = {item: 0 for item in MAP_PALETTE.keys()}
    for tile_color in pixel_colors_found:
        for k, v in MAP_PALETTE.items():
            if v == (tile_color[0], tile_color[1], tile_color[2]):
                map_segmentation_tile_counts[k] += 1
                break  # skips to avoid double identification if the color is used twice -> e.g. divider and lane divider

    return map_segmentation_tile_counts

def trajectory_ranking(trajectory_list, target_location):
    """Compares the trajectories according to the trajectory_score, trajectory_end_distance_to_target and distance_traveled keys.
    Then it adds the resulting ranking number to the ranking key of the trajectory and returns the trajectory_list.
    Priority of the metrics: trajectory_score, trajectory_end_distance_to_target, distance_traveled."""
    sorting_attributes = []
    for i, trajectory in enumerate(trajectory_list):
        attributes = (i, trajectory["trajectory_score"], trajectory["trajectory_end_distance_to_target"], trajectory["distance_traveled"])
        sorting_attributes.append(attributes)

    sorted_trajectory_list = sorted(sorting_attributes, key=itemgetter(3), reverse=False)
    if target_location is not None:
        sorted_trajectory_list = sorted(sorted_trajectory_list, key=itemgetter(2), reverse=False)
    sorted_trajectory_list = sorted(sorted_trajectory_list, key=itemgetter(1), reverse=True)

    for rank, trajectory_sorting_attributes in enumerate(sorted_trajectory_list):
        trajectory_i = trajectory_sorting_attributes[0]
        trajectory_list[trajectory_i]["ranking"] = rank + 1

    return trajectory_list



"""FUNCTIONS RELATED TO: visualization"""



def run_object_detection_draw(bev_object_list, ego, target_location, canvas):
    """Draws the object detection data (bounding boxes representing the bev_objects) onto the passed canvas and returns the changed canvas.
    Note: This adapts the illustration implementation of the visualize_lidar function in the BEVFusion project.
    GitHub link: https://github.com/mit-han-lab/bevfusion/blob/326653dc06e0938edf1aae7d01efcd158ba83de5/mmdet3d/core/utils/visualize.py#L113
    """
    if target_location is not None:
        canvas = cv2.circle(canvas, (target_location["x"][0], target_location["y"][0]), 2, OBJECT_PALETTE["target_location"], 1)
    for i in range(0, 4):
        canvas = cv2.line(canvas, (int(ego["x"][i]), int(ego["y"][i])),(int(ego["x"][((i + 1) % 5)]), int(ego["y"][((i + 1) % 5)])),OBJECT_PALETTE[ego["name"]], line_thickness)
    for bev_object in bev_object_list:
        for i in range(0, 4):
            canvas = cv2.line(canvas, (int(bev_object["x"][i]), int(bev_object["y"][i])),(int(bev_object["x"][((i + 1) % 5)]), int(bev_object["y"][((i + 1) % 5)])),OBJECT_PALETTE[bev_object["name"]], line_thickness)
    return canvas


def run_trajectory_input_draw(canvas, trajectory_list):
    """Draws the trajectories onto the passed canvas by connecting the centers of each trajectory point by point. Ultimately, returns the updated canvas."""
    for trajectory_color_int, trajectory in enumerate(trajectory_list):
        if len(trajectory_list) == 1:
            trajectory_color_int = 0
        else:
            trajectory_color_int = trajectory_color_int + 1
        if len(trajectory["centers"]) > 1:
            trajectory_coordinates = trajectory["centers"]
            previous_coordinate = trajectory_coordinates[0]
            for i, trajectory_coordinate in enumerate(trajectory_coordinates[0:]):
                current_coordinate = trajectory_coordinates[i]
                canvas = cv2.line(canvas, current_coordinate, previous_coordinate, TRAJECTORY_COLORS.get(trajectory_color_int, (50, 255, 50)), 1)
                previous_coordinate = current_coordinate
    return canvas


def run_print(fpath, ego, target_location, bev_object_list, map_segmentation_square, trajectory_list = None, object_detection_legend = None, map_segmentation_legend = None, title_canvas = None):
    """Initiates the actual drawing and saving of the png images to the output folder (specified filepath)."""
    canvas = copy.deepcopy(map_segmentation_square)
    if trajectory_list is not None:
        canvas = run_trajectory_input_draw(canvas, trajectory_list)
    canvas = run_object_detection_draw(bev_object_list, ego, target_location, canvas)

    canvas = cv2.resize(canvas, (200 * 5, 200 * 5), interpolation=cv2.INTER_NEAREST)

    if title_canvas is not None:
        canvas = cv2.vconcat([title_canvas, canvas])
    if object_detection_legend is not None:
        canvas = cv2.vconcat([canvas, object_detection_legend])
    if map_segmentation_legend is not None:
        canvas = cv2.vconcat([canvas, map_segmentation_legend])

    output_path = ''.join([fpath, ".png"])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, canvas)


def run_clean_print(fpath, ego, target_location, bev_objects, map_segmentation_square, object_detection_legend, map_segmentation_legend):
    """Initiates a sequence that saves one image that illustrates the starting position of the ego and the target_location (if available)."""
    path_addition = f"_starting_position"
    title_canvas = np.zeros((60, 1000, 3), dtype=np.uint8)
    title_canvas = cv2.putText(title_canvas, f"starting position", (15, 40), 1, 2, TRAJECTORY_COLORS.get(0), 2)
    run_print(''.join([fpath, path_addition]), ego, target_location, bev_objects, map_segmentation_square, None, object_detection_legend, map_segmentation_legend, title_canvas)


def run_separate_trajectory_print(fpath, ego, target_location, bev_objects, map_segmentation_square, trajectory_list, object_detection_legend, map_segmentation_legend):
    """Initiates a sequence that saves one image per trajectory in the trajectory_list that illustrates the trajectory as a drawn line (connecting the coordinate values in its 'center' key)."""
    for trajectory_i, trajectory in enumerate(trajectory_list):
        single_trajectory_in_list = [trajectory]
        path_addition = f"_trajectory_{trajectory_i+1}"
        title_canvas = np.zeros((60, 1000, 3), dtype=np.uint8)
        title_canvas = cv2.putText(title_canvas, f"trajectory {trajectory_i+1}", (15, 40), 1, 2, TRAJECTORY_COLORS.get(0), 2)
        run_print(''.join([fpath, path_addition]), ego, target_location, bev_objects, map_segmentation_square, single_trajectory_in_list, object_detection_legend, map_segmentation_legend, title_canvas)


def run_separate_trajectory_step_print(fpath, ego, target_location, bev_objects, map_segmentation_square, trajectory_list, object_detection_legend, map_segmentation_legend):
    """Initiates a sequence that saves one image per movement for all trajectories in the trajectory_list. These sequences of images illustrate the EGO traveling/moving along the trajectories."""
    for trajectory_i, trajectory in enumerate(trajectory_list):
        ego_copy = copy.deepcopy(ego)
        single_trajectory_in_list = [trajectory]
        for move_i, move in enumerate(trajectory["movements"]):
            ego_copy = move_object(ego_copy, move)
            path_addition = f"_trajectory_{trajectory_i+1}_move_{move_i+1}"
            title_canvas = np.zeros((60, 1000, 3), dtype=np.uint8)
            title_canvas = cv2.putText(title_canvas, f"trajectory {trajectory_i+1} - step: {move_i+1} ", (15, 40), 1, 2, TRAJECTORY_COLORS.get(0), 2)
            run_print(''.join([fpath, path_addition]), ego_copy, target_location, bev_objects, map_segmentation_square, single_trajectory_in_list, object_detection_legend, map_segmentation_legend, title_canvas)


def draw_map_segmentation_legend(map_segmentation_data):
    """Draws and returns a map segmentation legend based on the detected segmentation classes. """
    used_segmentation_classes = map_segmentation_data['seg_classes']
    used_segmentation_classes.append("no_data")
    font_size = 2
    height = 60
    rectangle_size = 18
    x = 30
    y = 50
    line_width = 700
    seg_legend = np.zeros((height, 1000, 3), dtype=np.uint8)
    additional_line = np.zeros((height, 1000, 3), dtype=np.uint8)
    for segmentation_name, color in MAP_PALETTE.items():
        if segmentation_name in used_segmentation_classes:
            if x >= line_width:
                y = y + 50
                x = 30
                seg_legend = cv2.vconcat([seg_legend, additional_line])
            current_length = 150 + len(segmentation_name) * 15
            seg_legend = cv2.rectangle(seg_legend, (x, y), (x + rectangle_size, y - rectangle_size), color, -1)
            seg_legend = cv2.putText(seg_legend, f" : {segmentation_name}", (x + rectangle_size, y), 1, font_size, color, 2)
            x = x + current_length
    return seg_legend


def draw_object_detection_legend(bev_object_list, ego, target_location):
    """Draws and returns a object detection legend based on the bev_object_list, ego and target_location."""
    available_object_types = set()
    for detected_object in bev_object_list:
        available_object_types.add(detected_object["name"])
    available_object_types.add(ego["name"])
    if target_location is not None:
        available_object_types.add(target_location["name"])
    font_size = 2
    height = 60
    rectangle_size = 18
    x = 30
    y = 50
    line_width = 700
    det_legend = np.zeros((height, 1000, 3), dtype=np.uint8)
    additional_line = np.zeros((height, 1000, 3), dtype=np.uint8)
    for object_name, color in OBJECT_PALETTE.items():
        if object_name in available_object_types:
            if x >= line_width:
                y = y + 50
                x = 30
                det_legend = cv2.vconcat([det_legend, additional_line])
            current_length = 150 + len(object_name) * 15
            det_legend = cv2.rectangle(det_legend, (x, y), (x + rectangle_size, y - rectangle_size), color, 2)
            det_legend = cv2.putText(det_legend, f" : {object_name}", (x + rectangle_size, y), 1, font_size, color, 2)
            x = x + current_length
    return det_legend


"""MODULE SCOPE VALUES"""

OBJECT_PALETTE = {
    "car": (0, 158, 255),
    "truck": (71, 99, 255),
    "construction_vehicle": (70, 150, 233),
    "bus": (0, 69, 255),
    "trailer": (0, 140, 255),
    "barrier": (144, 128, 112),
    "motorcycle": (99, 61, 255),
    "bicycle": (60, 20, 220),
    "pedestrian": (255, 60, 0),
    "traffic_cone": (79, 79, 47),
    "EGO": (255, 0, 255),
    "target_location": (0, 255, 255),
}
""" BGR colors for objects:
Note: OBJECT_PALETTE adapts the implementation and color coding in the BEVFusion project.
GitHub link: https://github.com/mit-han-lab/bevfusion/blob/326653dc06e0938edf1aae7d01efcd158ba83de5/mmdet3d/core/utils/visualize.py#L15 """

MAP_PALETTE = {
    "drivable_area": (227, 206, 166),
    "road_segment": (180, 120, 31),
    "road_block": (138, 223, 178),
    "lane": (44, 160, 51),
    "ped_crossing": (153, 154, 251),
    "walkway": (28, 26, 227),
    "stop_line": (111, 191, 180),
    "carpark_area": (0, 127, 180),
    "road_divider": (214, 178, 202),
    "lane_divider": (154, 61, 106),
    "divider": (154, 61, 106),
    "no_data": (240, 240, 240), #background
}
""" BGR colors for segmentation classes
Note: MAP_PALETTE adapts the implementation and color coding of the BEVFusion project.
GitHub link: https://github.com/mit-han-lab/bevfusion/blob/326653dc06e0938edf1aae7d01efcd158ba83de5/mmdet3d/core/utils/visualize.py#L28 """

RATING_REF = {
    "drivable_area": 0,
    "road_segment": 0,
    "road_block": 0,
    "lane": 0,
    "ped_crossing": 0,
    "walkway": -10,
    "stop_line": 0,
    "carpark_area": 0,
    "road_divider": 0,
    "lane_divider": 0,
    "divider": 0,
    "no_data": 0,  # background
}
""" scoring values - being placed on top of certain segmentations gives negative values to the score """
TRAJECTORY_COLORS = {
    0: (50, 200, 0),
    1: (50, 200, 50),
    2: (50, 200, 150),
    3: (250, 255, 50)
}
""" BGR colors for different trajectories """


""" predefined values for the background color, movement unit, line thickness and collision punishment """
background = (240, 240, 240)
move_unit = 1
line_thickness = 1
collision_punishment = -10



"""SCRIPT"""

"""
This section is executed when running the trajectory_evaluation.py script.
It is responsible for setting up a variety of variables but most notably it will call the different keyboard input
functions that allow the user to interact with the script and input which scene they want to load, where to place the
ego vehicle, the target location, and input the trajectories.
Ultimately it does call the visualization functions that save the output images and the overview files in the the
output folder. 
"""
def parse_args():
    parser = argparse.ArgumentParser(
        description="Trajectory evaluation and visualization for published BEV scenarios."
    )
    parser.add_argument(
        "--load-scene",
        type=int,
        help="Load a pre-saved scenario state and generate outputs without interactive setup.",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory containing det/seg pickles and the save/ subdirectory.",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory for generated PNGs and overview text files.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    trajectory_list = []
    flags = {"scene_selection_input_active": True, "target_location_input_active": True, "ego_positioning_input_active": True,
             "ego_trajectory_input_active": True, "load_state_active": False, "create_new_trajectory_flag": True,
             "exit_flag": False}
    scene_number = 0

    if args.load_scene is not None:
        scene_number = args.load_scene
        flags["scene_selection_input_active"] = False
        flags["target_location_input_active"] = False
        flags["ego_positioning_input_active"] = False
        flags["ego_trajectory_input_active"] = False
        flags["load_state_active"] = True

    while flags["scene_selection_input_active"] and not flags["exit_flag"]:
        scene_number, flags = scene_selection_keyboard_input(flags)

    fpath = os.path.join(args.output_dir, f"scene_{scene_number}")
    segmentation_path = os.path.join(args.data_dir, f"seg_vis_data_count_{scene_number}.pkl")
    detection_path = os.path.join(args.data_dir, f"det_vis_data_count_{scene_number}.pkl")
    save_path = os.path.join(args.data_dir, "save", f"save_{scene_number}.pkl")

    object_detection_data = open_pickle_object_detection_data(detection_path)
    map_segmentation_data = open_pickle_map_segmentation_data(segmentation_path)
    bev_object_list, ego, target_location = setup_bev_objects(object_detection_data)
    map_segmentation_matrix = setup_map_segmentation_matrix(map_segmentation_data)

    if flags["load_state_active"] and not flags["exit_flag"]:
        ego, target_location, trajectory_list = load_state(save_path)

    while flags["target_location_input_active"] and not flags["exit_flag"]:
        run_print(fpath, ego, target_location, bev_object_list, map_segmentation_matrix)
        target_location, flags = target_location_keyboard_input(target_location, flags)

    while flags["ego_positioning_input_active"] and not flags["exit_flag"]:
        run_print(fpath, ego, target_location, bev_object_list, map_segmentation_matrix)
        score_ego_position(bev_object_list, map_segmentation_matrix, ego, target_location, "test", True)
        ego, flags = ego_position_keyboard_input(ego, flags)

    ego_dummy = copy.deepcopy(ego)
    while flags["ego_trajectory_input_active"] and not flags["exit_flag"]:
        run_print(fpath, ego_dummy, target_location, bev_object_list, map_segmentation_matrix, trajectory_list)
        trajectory_list, ego_dummy, flags = create_trajectory_keyboard_input(ego, ego_dummy, target_location, trajectory_list, flags, save_path)

    if not flags["exit_flag"]:
        trajectory_list = trajectory_evaluation(bev_object_list, map_segmentation_matrix, ego, target_location, trajectory_list)

        object_detection_legend = draw_object_detection_legend(bev_object_list, ego, target_location)
        map_segmentation_legend = draw_map_segmentation_legend(map_segmentation_data)

        run_print(fpath, ego, target_location, bev_object_list, map_segmentation_matrix, trajectory_list, object_detection_legend, map_segmentation_legend)
        run_clean_print(fpath, ego, target_location, bev_object_list, map_segmentation_matrix, object_detection_legend, map_segmentation_legend)
        run_separate_trajectory_print(fpath, ego, target_location, bev_object_list, map_segmentation_matrix, trajectory_list, object_detection_legend, map_segmentation_legend)
        run_separate_trajectory_step_print(fpath, ego, target_location, bev_object_list, map_segmentation_matrix, trajectory_list, object_detection_legend, map_segmentation_legend)

        trajectory_list = trajectory_ranking(trajectory_list, target_location)
        save_overview_txt_file(fpath, scene_number, ego, target_location, trajectory_list)
