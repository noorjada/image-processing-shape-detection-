import cv2
import numpy as np

# Load the image
image_path = "F:\path-image.png"  # Use double backslashes for Windows file paths
image = cv2.imread(image_path)

# Check if image is loaded properly
if image is None:
    raise FileNotFoundError(f"Image not found at path: {image_path}")

# Preprocess the image
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blurred, 50, 150)

# Detect shapes using contours
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Function to detect shape
def detect_shape(c):
    shape = "unidentified"
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.04 * peri, True)
    if len(approx) == 3:
        shape = "Triangle"
    elif len(approx) == 4:
        (x, y, w, h) = cv2.boundingRect(approx)
        ar = w / float(h)
        shape = "Square" if ar >= 0.95 and ar <= 1.05 else "Rectangle"
    elif len(approx) > 4:
        shape = "Circle"
    return shape

# Function to detect color
def detect_color(c, image):
    mask = np.zeros(image.shape[:2], dtype="uint8")
    cv2.drawContours(mask, [c], -1, 255, -1)
    mean = cv2.mean(image, mask=mask)[:3]
    return mean

# Define color ranges
def get_color_name(mean):
    colors = {
        "Red": (255, 0, 0),
        "Green": (0, 255, 0),
        "Blue": (0, 0, 255),
        "Cyan": (0, 255, 255),
        "Magenta": (255, 0, 255),
        "Yellow": (255, 255, 0),
        "Black": (0, 0, 0)
    }
    min_dist = float('inf')
    color_name = None
    for color, value in colors.items():
        dist = np.linalg.norm(np.array(mean) - np.array(value))
        if dist < min_dist:
            min_dist = dist
            color_name = color
    return color_name

shape_counts = {
    "Circle": {},
    "Triangle": {},
    "Rectangle": {},
    "Square": {}
}

# Function to label objects
def label_objects(cX, cY, shape, color_name):
    if shape == "Circle" and color_name == "Magenta":
        return "Tree class 2"
    elif shape == "Circle" and color_name == "Blue":
        return "House class 2"
    elif shape == "Circle" and color_name == "Cyan":
        return "Car"
    elif shape == "Circle" and color_name == "Black":
        return "Truck"
   
    
    elif shape == "Triangle" and color_name == "Blue":
        return "House class 2"
    elif shape == "Rectangle" and color_name == "Red":
        return "Car"
    elif shape == "Rectangle" and color_name == "Yellow":
        return "car"
    elif shape == "Rectangle" and color_name == "Cyan":
        return "House class 1"
    elif shape == "Rectangle" and color_name == "Black":
        return "Tree class 1"
        
    elif shape == "Rectangle" and color_name == "Red":
        return "House class 2"
   
    elif shape == "Square" and color_name == "Green":
        return "House class 2"
    return None

# Detect and label shapes
for c in contours:
    M = cv2.moments(c)
    if M["m00"] > 0:
        cX = int((M["m10"] / M["m00"]) + 0.5)
        cY = int((M["m01"] / M["m00"]) + 0.5)
        shape = detect_shape(c)
        
        if shape == "unidentified":
            continue
        
        color_mean = detect_color(c, image)
        color_name = get_color_name(color_mean)
        
        # Filter out invalid color detection
        if color_name not in ["Red", "Green", "Blue", "Cyan", "Magenta", "Yellow", "Black"]:
            continue
        
        object_label = label_objects(cX, cY, shape, color_name)
        
        if object_label:
            cv2.putText(image, object_label, (cX - 50, cY - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Count shapes and colors
        if color_name in shape_counts[shape]:
            shape_counts[shape][color_name] += 1
        else:
            shape_counts[shape][color_name] = 1

# Print the shape counts
for shape, colors in shape_counts.items():
    for color, count in colors.items():
        print(f"{shape}, {color}, {count}")

# Save the output image
output_image_path = "F:\\QOUTPUT.png"
cv2.imwrite(output_image_path, image)

print(f"Annotated image saved at: {output_image_path}")
