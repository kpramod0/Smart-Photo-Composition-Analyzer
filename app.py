import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from PIL.ExifTags import TAGS

st.title("Smart Photo Composition Analyzer")

uploaded_file = st.file_uploader("Upload Image", type=["jpg","jpeg","png"])

# -------- EXIF DATA --------
def get_exif_data(image):

    exif_data = image._getexif()
    metadata = {}

    if exif_data is not None:
        for tag, value in exif_data.items():
            tag_name = TAGS.get(tag, tag)
            metadata[tag_name] = value

    return metadata


# -------- RULE OF THIRDS --------
def draw_rule_of_thirds(img):

    h, w, _ = img.shape
    img_copy = img.copy()

    cv2.line(img_copy,(w//3,0),(w//3,h),(0,255,0),2)
    cv2.line(img_copy,(2*w//3,0),(2*w//3,h),(0,255,0),2)

    cv2.line(img_copy,(0,h//3),(w,h//3),(0,255,0),2)
    cv2.line(img_copy,(0,2*h//3),(w,2*h//3),(0,255,0),2)

    return img_copy


# -------- HISTOGRAM --------
def show_histogram(image):

    colors = ('b','g','r')

    plt.figure()

    for i,col in enumerate(colors):

        hist = cv2.calcHist([image],[i],None,[256],[0,256])
        plt.plot(hist,color=col)

    plt.title("RGB Histogram")
    plt.xlabel("Pixel Value")
    plt.ylabel("Frequency")

    st.pyplot(plt)


# -------- SHARPNESS --------
def detect_sharpness(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    variance = cv2.Laplacian(gray, cv2.CV_64F).var()

    if variance < 100:
        return "Blurry", variance
    else:
        return "Sharp", variance


# -------- NOISE --------
def detect_noise(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    noise = np.std(gray)

    return noise


# -------- EXPOSURE --------
def exposure_analysis(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness = np.mean(gray)

    if brightness < 80:
        return "Underexposed"
    elif brightness > 180:
        return "Overexposed"
    else:
        return "Balanced"


# -------- SCORE --------
def calculate_score(sharpness, noise, exposure):

    score = 0

    if sharpness == "Sharp":
        score += 30

    if noise < 50:
        score += 20

    if exposure == "Balanced":
        score += 30

    score += 20

    return score


# -------- SUGGESTIONS --------
def generate_suggestions(sharpness, noise, exposure):

    suggestions = []

    if sharpness == "Blurry":
        suggestions.append("Image appears blurry. Try better focus or use a tripod.")

    if noise > 50:
        suggestions.append("High noise detected. Use lower ISO or better lighting.")

    if exposure == "Underexposed":
        suggestions.append("Image is dark. Increase brightness or exposure.")

    if exposure == "Overexposed":
        suggestions.append("Image is too bright. Reduce exposure.")

    if not suggestions:
        suggestions.append("Good photo quality!")

    return suggestions


# -------- MAIN --------
if uploaded_file is not None:

    pil_image = Image.open(uploaded_file)

    image = np.array(pil_image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    st.subheader("Uploaded Image")
    st.image(pil_image)

    # -------- METADATA --------
    st.subheader("Camera Metadata")

    metadata = get_exif_data(pil_image)

    if metadata:

        important_tags = [
            "Model",
            "ISOSpeedRatings",
            "FNumber",
            "ExposureTime",
            "FocalLength",
            "DateTime"
        ]

        for tag in important_tags:
            if tag in metadata:
                st.write(f"{tag} : {metadata[tag]}")

        with st.expander("Show All Metadata"):
            for key,value in metadata.items():
                st.write(f"{key} : {value}")

    else:
        st.write("No EXIF data found in this image.")

    # -------- RULE OF THIRDS --------
    grid_img = draw_rule_of_thirds(image)

    st.subheader("Rule of Thirds Grid")
    st.image(grid_img, channels="BGR")

    # -------- HISTOGRAM --------
    st.subheader("Histogram Analysis")
    show_histogram(image)

    # -------- SHARPNESS --------
    sharpness,value = detect_sharpness(image)

    st.subheader("Sharpness Detection")
    st.write("Sharpness Value:",value)
    st.write("Result:",sharpness)

    # -------- NOISE --------
    noise = detect_noise(image)

    st.subheader("Noise Level")
    st.write("Noise Value:",noise)

    # -------- EXPOSURE --------
    exposure = exposure_analysis(image)

    st.subheader("Exposure Analysis")
    st.write(exposure)

    # -------- SCORE --------
    score = calculate_score(sharpness,noise,exposure)

    st.subheader("Photo Quality Score")
    st.write(score,"/ 100")

    # -------- SUGGESTIONS --------
    st.subheader("Suggestions")

    suggestions = generate_suggestions(sharpness,noise,exposure)

    for s in suggestions:
        st.write("•",s)