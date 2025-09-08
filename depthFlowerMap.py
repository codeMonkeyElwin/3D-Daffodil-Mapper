import pyrealsense2 as rs
import numpy as np
import cv2
from ultralytics import YOLO
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def plot_3d_coordinates(coordinates):# matplotlib plotting function for the final 3D coordinates
    fig = plt.figure()# to be called at the end of the program if 'p' is pressed
    ax = fig.add_subplot(111, projection='3d')
    x, y, z = zip(*coordinates)
    ax.scatter(x, y, z, c='r', marker='o')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.title('3D Coordinates of Detected Flowers in meters')
    plt.show()

pipeline = rs.pipeline()# configuring depth and color streams
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)# start streaming on the depth camera

model_path = os.path.join(r'C:/Users/elwoo/Documents/coding/python/runs/detect/train14/weights/best.pt')# load my custom YOLO model
model = YOLO(model_path)
threshold = 0.7

try:
    frames = pipeline.wait_for_frames()
    depth_frame = frames.get_depth_frame()
    color_frame = frames.get_color_frame()
    depth_image = np.asanyarray(depth_frame.get_data())
    color_image = np.asanyarray(color_frame.get_data())
    depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)# applying a colormap on the depth image

    results = model(color_image)#  performing YOLO detection

    coordinates = []

    for result in results:# processing detected flowers
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        for box, confidence, class_id in zip(boxes, confidences, class_ids):
            if confidence > threshold:
                x1, y1, x2, y2 = box.astype(int)
                label = result.names[class_id]
                cv2.rectangle(color_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(color_image, f"{label} {confidence:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2 # depth of the detected flower
                depth = depth_frame.get_distance(center_x, center_y)
                print(f"Detected {label} at depth: {depth:.2f} meters")
                point = rs.rs2_deproject_pixel_to_point(depth_frame.profile.as_video_stream_profile().intrinsics, [center_x, center_y], depth)# 3D coordinates of the detected flower
                print(f"3D coordinates of {label}: X: {point[0]:.4f}, Y: {point[1]:.4f}, Z: {point[2]:.4f}")
                
                coordinates.append(point)
    images = np.hstack((color_image, depth_colormap))
    cv2.namedWindow('Depth Cam Flower Map', cv2.WINDOW_AUTOSIZE)# display flower detection and depth cam image
    cv2.imshow('Depth Cam Flower Map', images)

    while True:
        key = cv2.waitKey(1)
        if key & 0xFF == ord('q'):
            break
        elif key & 0xFF == ord('p'): # show a plot of 3D points when wait-key 'p' is pressed
            plot_3d_coordinates(coordinates)

finally:
    pipeline.stop() # stop streaming
    cv2.destroyAllWindows()