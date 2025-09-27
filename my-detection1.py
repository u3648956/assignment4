import os
import glob
from jetson_inference import detectNet
from jetson_utils import videoOutput, loadImage

# Initialize the detection network
net = detectNet("ssd-mobilenet-v2", threshold=0.5)

# Set the folder path
folder_path = "/home/nvidia/jetson-inference/data/image1"

# Get list of image files in the folder (adjust extensions as needed)
image_files = sorted(glob.glob(os.path.join(folder_path, "*.jpg")))

# Initialize the display window
display = videoOutput("my_images1")  # or use 'my_images' if you want to save

# Loop over images repeatedly
while display.IsStreaming():
    for image_path in image_files:
        # Load the image from disk
        img = loadImage(image_path)
        if img is None:
            continue  # skip if loading fails

        # Run detection
        detections = net.Detect(img)
        print(detections)

        # Render the image with detections
        display.Render(img)

        # Update status bar with FPS info
        display.SetStatus("Object Detection | Network {:.0f} FPS".format(net.GetNetworkFPS()))

        # Optional: add a delay if needed
        # time.sleep(0.1)


