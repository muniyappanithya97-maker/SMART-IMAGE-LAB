import streamlit as st
st.set_page_config(page_title="SMART IMAGE LAB", page_icon="🔬", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
div[data-testid="stRadio"] label,
div[data-testid="stRadio"] label *,
div[data-testid="stRadio"] p {
    color: #172554 !important;
    opacity: 1 !important;
    font-size: 18px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

import numpy as np
import cv2
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from io import BytesIO
import time
import random


# ---------- THEME ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#172554; --muted:#52627f; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp {
 background:
 radial-gradient(circle at 8% 8%, rgba(255,190,118,.38), transparent 27%),
 radial-gradient(circle at 92% 12%, rgba(139,212,255,.42), transparent 26%),
 radial-gradient(circle at 80% 88%, rgba(199,160,255,.32), transparent 28%),
 linear-gradient(135deg,#f5f7ff 0%,#eefaff 48%,#fff4f2 100%);
 color:var(--ink);
}
[data-testid="stSidebar"] {
 background:linear-gradient(180deg,#172554 0%,#273c85 52%,#5b3b9e 100%);
}
[data-testid="stSidebar"] * { color:#fff !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:8px 10px; border-radius:10px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#172554; }
.hero {
 padding:32px 34px; border-radius:26px; color:white;
 background:linear-gradient(120deg,#263b86 0%,#4768c7 42%,#8a55b5 100%);
 box-shadow:0 16px 40px rgba(39,60,133,.20); margin-bottom:22px;
}
.hero h1 {color:white !important;font-size:2.5rem;margin:0 0 8px 0;}
.hero p {color:#edf2ff;font-size:1.05rem;margin:0;}
.panel {
 background:rgba(255,255,255,.82); border:1px solid rgba(130,150,210,.20);
 border-radius:20px; padding:18px 20px; box-shadow:0 8px 26px rgba(44,62,120,.07);
}
.metric {
 background:linear-gradient(145deg,#ffffff,#edf4ff); border:1px solid #dce6ff;
 border-radius:18px;padding:16px;text-align:center;
}
.metric strong {font-size:1.8rem;color:#334da0;display:block;}
.metric span {font-size:.88rem;color:#52627f;}
div.stButton > button, div.stDownloadButton > button {
 border:0;border-radius:12px;background:linear-gradient(90deg,#3758b7,#8053b5);
 color:white;font-weight:700;padding:.55rem 1rem;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {color:white;border:0;filter:brightness(1.08);}
div[data-testid="stFileUploader"] {background:rgba(255,255,255,.72);padding:14px;border-radius:16px;border:1px dashed #9baee8;}
.small-note {color:#5a6786;font-size:.9rem;}

/* STRONG SIDEBAR TEXT VISIBILITY FIX */
section[data-testid="stSidebar"] [data-testid="stRadio"] label,
section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
section[data-testid="stSidebar"] [data-testid="stRadio"] label span,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
    color: #FFFFFF !important;
    opacity: 1 !important;
    font-size: 16px !important;
    font-weight: 700 !important;
}

/* Make workspace text visible */
section[data-testid="stSidebar"] {
    color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)

PAGES = [
    "🏠 Home",
    "📤 Upload Image",
    "🧩 Pixel Matrix Explorer",
    "➗ Matrix Operations",
    "🎨 Image Processing Studio",
    "🌀 Convolution Lab",
    "🔎 Edge Detection",
    "🧠 Object & Shape Analysis",
    "↔️ Before / After",
    "📊 Charts & Histogram",
    "📚 Learn Computer Vision",
    "🧪 Quiz & Experiments",
    "🏗️ System Architecture",
    "ℹ️ About Project",

    "🌈 RGB Channel Separation",
    "📐 Image Resizing & Interpolation",
    "🔬 Morphological Operations",
    "⚫ Image Thresholding",
    "🧩 Image Segmentation",
    "📄 Experiment Report Generator",
    "🎮 Fun Zone",

"🤖 Live Object Detection",
"🎨 Smart Colour Palette",
"✂️ Background Remover",
"✨ Image Enhancement Lab",
"😊 Face Detection",
"🔍 Feature Detection Lab",
"🖼️ Image Similarity Checker",
"📜 Image Processing History",

]

if "page" not in st.session_state: st.session_state.page = PAGES[0]
if "image" not in st.session_state: st.session_state.image = None
if "processed" not in st.session_state: st.session_state.processed = None
if "processed_name" not in st.session_state: st.session_state.processed_name = "Processed image"
if "history" not in st.session_state: st.session_state.history = []
if "quiz_score" not in st.session_state: st.session_state.quiz_score = 0

with st.sidebar:
    st.markdown("## 🔬 SMART IMAGE LAB")
    st.caption("Matrix Operations in Computer Vision")
    st.markdown("---")
    selected = st.radio("NAVIGATION", PAGES, index=PAGES.index(st.session_state.page))
    st.session_state.page = selected
    st.markdown("---")
    st.markdown("**Your workspace**")
    st.write("🖼️ Image loaded" if st.session_state.image is not None else "📭 No image uploaded")
    st.write("✨ Processed result ready" if st.session_state.processed is not None else "⏳ No result yet")
    if st.button("↻ Reset workspace", use_container_width=True):
        st.session_state.image = None
        st.session_state.processed = None
        st.session_state.history = []
        st.rerun()
    st.markdown("---")
    st.caption("Learn • Experiment • Visualize")

def hero(title, subtitle, emoji="✨"):
    st.markdown(f'<div class="hero"><h1>{emoji} {title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def need_image():
    if st.session_state.image is None:
        st.info("Upload an image first using **📤 Upload Image** in the sidebar.")
        return False
    return True

def to_rgb(arr):
    if arr is None: return None
    if len(arr.shape) == 2: return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)

def set_result(arr, label):
    st.session_state.processed = arr.copy()
    st.session_state.processed_name = label
    st.session_state.history.append(label)

def image_download(arr, filename="processed_image.png"):
    rgb = to_rgb(arr)
    im = Image.fromarray(rgb)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()

def matrix_download(mat):
    return pd.DataFrame(mat).to_csv(index=False).encode("utf-8")

def display_pair(original, result, left="Original", right="Result"):
    c1,c2=st.columns(2)
    with c1:
        st.markdown(f"**{left}**")
        st.image(to_rgb(original), use_container_width=True)
    with c2:
        st.markdown(f"**{right}**")
        st.image(to_rgb(result), use_container_width=True)

def make_kernel(name):
    kernels = {
        "Edge emphasis": np.array([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]],dtype=np.float32),
        "Sharpen": np.array([[0,-1,0],[-1,5,-1],[0,-1,0]],dtype=np.float32),
        "Box blur": np.ones((3,3),dtype=np.float32)/9,
        "Emboss": np.array([[-2,-1,0],[-1,1,1],[0,1,2]],dtype=np.float32)
    }
    return kernels[name]

# ---------- PAGES ----------
page = st.session_state.page

if page == "🏠 Home":
    hero("See the mathematics inside every image", "An interactive computer-vision playground: turn pixels into matrices, apply mathematical operations, and understand how images are transformed.", "🌈")
    cols=st.columns(4)
    for col,number,label in zip(cols,["14","8+","3×3","1"],["Learning pages","Image experiments","Convolution kernel","Upload to begin"]):
        with col: st.markdown(f'<div class="metric"><strong>{number}</strong><span>{label}</span></div>',unsafe_allow_html=True)
    st.write("")
    st.markdown("### Explore the lab")
    cards=st.columns(3)
    items=[
        ("🧩 Pixel Matrix Explorer","Inspect pixel values and see how a picture becomes numbers."),
        ("➗ Matrix Operations","Try addition, subtraction and scalar multiplication."),
        ("🎨 Image Processing Studio","Apply grayscale, blur, sharpen, brightness and contrast."),
        ("🌀 Convolution Lab","Experiment with 3×3 filters and kernels."),
        ("🔎 Edge Detection","Highlight boundaries and shapes in an image."),
        ("📊 Charts & Histogram","Understand the distribution of pixel intensities.")
    ]
    for i,(title,desc) in enumerate(items):
        with cards[i%3]:
            st.markdown(f'<div class="panel"><h3>{title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
    st.write("")
    st.info("Getting started: open **Upload Image**, choose a clear JPG or PNG, then explore the pages from the sidebar.")

elif page == "📤 Upload Image":
    hero("Upload your image", "Start an experiment with a photo, drawing, object or sample image.", "📤")
    uploaded=st.file_uploader("Choose an image",type=["png","jpg","jpeg","webp"])
    if uploaded:
        try:
            pil=Image.open(uploaded).convert("RGB")
            arr=cv2.cvtColor(np.array(pil),cv2.COLOR_RGB2BGR)
            st.session_state.image=arr
            st.session_state.processed=None
            st.success(f"Image loaded: {pil.width} × {pil.height} pixels")
        except Exception as e: st.error(f"Could not read this image: {e}")
    if st.session_state.image is not None:
        st.image(to_rgb(st.session_state.image),caption="Your original image",use_container_width=True)
        h,w=st.session_state.image.shape[:2]
        a,b,c=st.columns(3)
        a.metric("Width",f"{w} px"); b.metric("Height",f"{h} px"); c.metric("Channels","3 (RGB)")
        st.caption("Tip: use a reasonably small image for faster processing.")

elif page == "🧩 Pixel Matrix Explorer":
    hero("Pixel Matrix Explorer", "A digital image is a grid. Each pixel stores numerical colour information.", "🧩")
    if need_image():
        gray=cv2.cvtColor(st.session_state.image,cv2.COLOR_BGR2GRAY)
        max_side=20
        h,w=gray.shape
        r=st.slider("Rows to inspect",1,min(max_side,h),min(10,h))
        c=st.slider("Columns to inspect",1,min(max_side,w),min(10,w))
        mat=gray[:r,:c]
        st.markdown("#### Grayscale pixel matrix")
        st.dataframe(pd.DataFrame(mat),use_container_width=True)
        st.download_button("⬇️ Download this matrix as CSV",matrix_download(mat),"pixel_matrix.csv","text/csv")
        fig,ax=plt.subplots(figsize=(max(4,c*.45),max(3,r*.4)))
        ax.imshow(mat,cmap="gray",vmin=0,vmax=255)
        ax.set_xticks(range(c)); ax.set_yticks(range(r)); ax.set_title("Pixel grid (brightness 0–255)")
        for y in range(r):
            for x in range(c): ax.text(x,y,str(int(mat[y,x])),ha="center",va="center",fontsize=7,color="red" if mat[y,x]>150 else "cyan")
        st.pyplot(fig); plt.close(fig)
        st.caption("0 represents black, 255 represents white, and values in between represent different brightness levels.")

elif page == "➗ Matrix Operations":
    hero("Matrix Operations", "Use arithmetic on pixel values and observe how the numerical result changes.", "➗")
    if need_image():
        gray=cv2.cvtColor(st.session_state.image,cv2.COLOR_BGR2GRAY)
        sample=cv2.resize(gray,(6,6),interpolation=cv2.INTER_AREA).astype(np.int16)
        st.markdown("#### Choose an operation")
        operation=st.selectbox("Operation",["Add a constant","Subtract a constant","Multiply by a scalar","Element-wise addition","Element-wise subtraction"])
        if operation in ["Add a constant","Subtract a constant"]: value=st.slider("Constant",0,100,30)
        elif operation=="Multiply by a scalar": value=st.slider("Scalar",0.1,3.0,1.5,0.1)
        else: value=None
        if operation=="Add a constant": result=np.clip(sample+value,0,255)
        elif operation=="Subtract a constant": result=np.clip(sample-value,0,255)
        elif operation=="Multiply by a scalar": result=np.clip(sample*value,0,255)
        elif operation=="Element-wise addition": result=np.clip(sample+np.fliplr(sample),0,255)
        else: result=np.clip(sample-np.fliplr(sample),0,255)
        a,b=st.columns(2)
        with a: st.markdown("**Original 6×6 matrix**"); st.dataframe(pd.DataFrame(sample),use_container_width=True)
        with b: st.markdown("**Result matrix**"); st.dataframe(pd.DataFrame(result.astype(int)),use_container_width=True)
        st.download_button("⬇️ Download result matrix CSV",matrix_download(result.astype(int)),"matrix_result.csv","text/csv")
        st.info("Pixel values are clipped to the valid 0–255 range so the result can be displayed as an image.")

elif page == "🎨 Image Processing Studio":
    hero("Image Processing Studio", "Apply common image transformations and compare the result with the original.", "🎨")
    if need_image():
        mode=st.selectbox("Choose a transformation",["Grayscale","Gaussian blur","Sharpen","Brightness","Contrast","Sepia tone"])
        src=st.session_state.image
        if mode=="Grayscale": result=cv2.cvtColor(src,cv2.COLOR_BGR2GRAY)
        elif mode=="Gaussian blur":
            k=st.slider("Blur strength",3,31,9,step=2); result=cv2.GaussianBlur(src,(k,k),0)
        elif mode=="Sharpen":
            kernel=np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
            result=cv2.filter2D(src,-1,kernel)
        elif mode=="Brightness":
            amount=st.slider("Brightness adjustment",-100,100,30); result=cv2.convertScaleAbs(src,alpha=1,beta=amount)
        elif mode=="Contrast":
            factor=st.slider("Contrast factor",0.5,2.5,1.3,0.1); result=cv2.convertScaleAbs(src,alpha=factor,beta=0)
        else:
            rgb=to_rgb(src).astype(np.float32)
            sepia=np.array([[.393,.769,.189],[.349,.686,.168],[.272,.534,.131]])
            result=np.clip(rgb@sepia.T,0,255).astype(np.uint8)
            result=cv2.cvtColor(result,cv2.COLOR_RGB2BGR)
        display_pair(src,result,"Original","Processed")
        if st.button("Save this result to comparison page"): set_result(result,mode); st.success("Result saved!")
        st.download_button("⬇️ Download processed image",image_download(result),f"{mode.lower().replace(' ','_')}.png","image/png")

elif page == "🌀 Convolution Lab":
    hero("Convolution Lab", "A kernel is a small matrix that slides across an image and calculates new pixel values.", "🌀")
    if need_image():
        preset=st.selectbox("Choose a 3×3 kernel",["Edge emphasis","Sharpen","Box blur","Emboss","Custom"])
        if preset=="Custom":
            st.write("Enter values for your own 3×3 kernel.")
            vals=[]
            for i in range(3):
                row=st.columns(3)
                for j in range(3): vals.append(row[j].number_input(f"K{i+1}{j+1}",value=1.0 if i==1 and j==1 else 0.0,key=f"k{i}{j}"))
            kernel=np.array(vals,dtype=np.float32).reshape(3,3)
        else: kernel=make_kernel(preset)
        st.markdown("**Kernel matrix**")
        st.dataframe(pd.DataFrame(kernel),use_container_width=True)
        src=st.session_state.image
        result=cv2.filter2D(src,-1,kernel)
        display_pair(src,result,"Original","Convolution output")
        if st.button("Save convolution result"): set_result(result,f"Convolution: {preset}"); st.success("Saved!")
        st.download_button("⬇️ Download result",image_download(result),"convolution_result.png","image/png")
        st.caption("Convolution applies a kernel to a neighbourhood of pixels. Different kernels create different effects.")

elif page == "🔎 Edge Detection":
    hero("Edge Detection", "Find areas where brightness changes sharply. These boundaries can reveal object outlines.", "🔎")
    if need_image():
        gray=cv2.cvtColor(st.session_state.image,cv2.COLOR_BGR2GRAY)
        c1,c2=st.columns(2)
        low=c1.slider("Lower threshold",0,255,80)
        high=c2.slider("Upper threshold",0,255,160)
        edges=cv2.Canny(gray,low,high)
        display_pair(st.session_state.image,edges,"Original","Detected edges")
        if st.button("Save edge result"): set_result(edges,"Canny edge detection"); st.success("Saved!")
        st.download_button("⬇️ Download edge image",image_download(edges),"edges.png","image/png")
        st.caption("Canny edge detection uses two thresholds to decide which intensity changes are likely to be edges.")

elif page == "🧠 Object & Shape Analysis":
    hero("Object & Shape Analysis", "Detect contour regions and estimate their geometric properties.", "🧠")
    if need_image():
        gray=cv2.cvtColor(st.session_state.image,cv2.COLOR_BGR2GRAY)
        blur=cv2.GaussianBlur(gray,(5,5),0)
        threshold=st.slider("Binary threshold",0,255,127)
        _,binary=cv2.threshold(blur,threshold,255,cv2.THRESH_BINARY)
        contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        output=st.session_state.image.copy()
        rows=[]
        for i,cnt in enumerate(sorted(contours,key=cv2.contourArea,reverse=True)[:30],1):
            area=float(cv2.contourArea(cnt))
            if area<10: continue
            x,y,w,h=cv2.boundingRect(cnt)
            perimeter=float(cv2.arcLength(cnt,True))
            cv2.rectangle(output,(x,y),(x+w,y+h),(40,220,120),2)
            cv2.putText(output,str(i),(x,max(15,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(30,80,240),1)
            rows.append({"Region":i,"Area (pixels²)":round(area,2),"Perimeter (pixels)":round(perimeter,2),"Width":w,"Height":h})
        display_pair(st.session_state.image,output,"Original","Contour regions")
        st.write(f"**Regions detected:** {len(rows)}")
        if rows: st.dataframe(pd.DataFrame(rows),use_container_width=True)
        st.warning("This page detects image regions and contours. It does not identify semantic object names (for example, it cannot confirm that a region is a bottle).")

elif page == "↔️ Before / After":
    hero("Before & After Comparison", "Compare your uploaded image with the latest saved processing result.", "↔️")
    if need_image():
        if st.session_state.processed is not None:
            display_pair(st.session_state.image,st.session_state.processed,"Before — original","After — "+st.session_state.processed_name)
            st.download_button("⬇️ Download comparison result",image_download(st.session_state.processed),"comparison_result.png","image/png")
        else:
            st.info("No processed result has been saved yet. Open Image Processing Studio, Convolution Lab or Edge Detection and click its Save button.")
        if st.session_state.history:
            st.markdown("**Recent saved experiments**")
            for item in st.session_state.history[-8:]: st.write("• "+item)

elif page == "📊 Charts & Histogram":
    hero("Charts & Histogram", "A histogram shows how many pixels have each brightness value.", "📊")
    if need_image():
        gray=cv2.cvtColor(st.session_state.image,cv2.COLOR_BGR2GRAY)
        hist=cv2.calcHist([gray],[0],None,[256],[0,256]).flatten()
        fig,ax=plt.subplots(figsize=(10,3.5))
        ax.plot(np.arange(256),hist); ax.set_title("Grayscale intensity histogram")
        ax.set_xlabel("Brightness value (0 = black, 255 = white)"); ax.set_ylabel("Number of pixels"); ax.grid(alpha=.2)
        st.pyplot(fig); plt.close(fig)
        c1,c2,c3=st.columns(3)
        c1.metric("Mean brightness",f"{gray.mean():.1f}")
        c2.metric("Minimum",str(int(gray.min())))
        c3.metric("Maximum",str(int(gray.max())))
        st.download_button("⬇️ Download histogram data CSV",pd.DataFrame({"Brightness":np.arange(256),"Pixel count":hist.astype(int)}).to_csv(index=False).encode(),"histogram.csv","text/csv")

elif page == "📚 Learn Computer Vision":
    hero("Learn Computer Vision", "Short explanations of the mathematics behind the experiments.", "📚")
    lessons=[
        ("1. What is a digital image?","A digital image is made of tiny picture elements called pixels. A grayscale pixel is represented by a brightness value from 0 to 255."),
        ("2. What is a matrix?","A matrix is a rectangular arrangement of numbers. An image can be represented as one matrix for grayscale or multiple matrices for colour channels."),
        ("3. What are matrix operations?","Addition, subtraction and scalar multiplication change numerical pixel values. Display systems limit brightness values to the valid range."),
        ("4. What is a filter?","A filter changes an image to create an effect such as smoothing, sharpening or highlighting details."),
        ("5. What is convolution?","Convolution applies a small matrix called a kernel to neighbouring pixels and calculates a new value for the centre pixel."),
        ("6. What is edge detection?","Edge detection highlights places where image intensity changes quickly, often revealing boundaries."),
        ("7. What is a histogram?","A histogram counts how many pixels have each brightness value and helps describe image contrast.")
    ]
    for title,body in lessons:
        with st.expander(title): st.write(body)
    st.markdown("### Where is this used?")
    st.write("Medical image analysis • Quality inspection • Robotics • Document scanning • Photography • Satellite imagery")

elif page == "🧪 Quiz & Experiments":
    hero("Quiz & Experiments", "Check your understanding and try a guided mini experiment.", "🧪")
    questions=[
        ("What is the smallest basic picture element?",["Pixel","Kernel","Contour","Histogram"],0,"A pixel is the smallest addressable element of a digital image."),
        ("Which grayscale value represents black?",["255","128","0","Any value"],2,"0 is black and 255 is white in the common 8-bit grayscale representation."),
        ("What is the small matrix used in convolution called?",["Histogram","Kernel","Canvas","Channel"],1,"A kernel is the small matrix applied across an image."),
        ("Which operation can increase brightness by adding a positive value?",["Addition","Division","Contour tracing","Cropping"],0,"Adding a positive constant can increase pixel brightness, subject to clipping.")
    ]
    score=0
    for i,(q,opts,correct,explain) in enumerate(questions):
        ans=st.radio(q,opts,key=f"quiz{i}")
        if opts.index(ans)==correct:
            score+=1
            st.caption("Correct — "+explain)
        else: st.caption("Review: "+explain)
    st.metric("Your score",f"{score} / {len(questions)}")
    st.markdown("### Mini experiment")
    st.write("Upload one image. Apply grayscale, then blur, then edge detection. Observe which details disappear and which boundaries remain visible.")

elif page == "🏗️ System Architecture":
    hero("System Architecture", "A simple view of how data moves through SMART IMAGE LAB.", "🏗️")
    st.markdown("""
    <div class="panel" style="text-align:center">
      <div style="background:#e4edff;padding:16px;border-radius:14px"><b>1. User selects an image</b><br><small>JPG / PNG / WEBP</small></div>
      <div style="font-size:24px;padding:6px">⬇️</div>
      <div style="background:#e8f8f3;padding:16px;border-radius:14px"><b>2. Image input and validation</b><br><small>Read image and convert to pixel array</small></div>
      <div style="font-size:24px;padding:6px">⬇️</div>
      <div style="background:#fff1df;padding:16px;border-radius:14px"><b>3. Matrix representation</b><br><small>NumPy arrays • RGB channels • Grayscale matrix</small></div>
      <div style="font-size:24px;padding:6px">⬇️</div>
      <div style="background:#f1eaff;padding:16px;border-radius:14px"><b>4. Image processing</b><br><small>OpenCV • Matrix arithmetic • Convolution • Edge detection</small></div>
      <div style="font-size:24px;padding:6px">⬇️</div>
      <div style="background:#ffeaf0;padding:16px;border-radius:14px"><b>5. Results and visualization</b><br><small>Before/after • Charts • CSV / PNG downloads</small></div>
    </div>
    """,unsafe_allow_html=True)
    st.markdown("### Technology stack")
    st.write("**Python** — programming language  |  **Streamlit** — multipage web interface  |  **NumPy** — matrix calculations  |  **OpenCV** — image processing  |  **Pillow** — image loading  |  **Pandas** — matrix and CSV tables  |  **Matplotlib** — charts")

elif page == "ℹ️ About Project":
    hero("About SMART IMAGE LAB", "Interactive Image Processing and Matrix Operations in Computer Vision.", "ℹ️")
    st.markdown("### Project objective")
    st.write("To demonstrate how digital images can be represented as numerical matrices and how mathematical operations and image-processing techniques transform those matrices.")
    st.markdown("### Problem statement")
    st.write("Many learners can see an image change but may not understand the numerical operations happening behind the scenes. This project makes those operations visible and interactive.")
    st.markdown("### Objectives")
    st.write("• Convert uploaded images into pixel matrices.\\n• Demonstrate arithmetic matrix operations.\\n• Apply filters using convolution kernels.\\n• Explore grayscale conversion and edge detection.\\n• Visualize results using comparisons, tables and charts.")
    st.markdown("### Conclusion")
    st.success("SMART IMAGE LAB provides a hands-on way to understand the relationship between mathematics, pixels and computer vision. It demonstrates fundamental image-processing operations through an interactive website.")
    st.markdown("### Limitations")
    st.write("The contour module detects regions and shapes, not object identities. The project runs locally unless it is separately deployed to a hosting service.")
    st.markdown("### Run command")
    st.code("py -3.12 -m streamlit run app.py",language="powershell")
elif page == "🌈 RGB Channel Separation":
    hero("RGB Channel Separation",
         "Explore how red, green and blue channels combine to create a colour image.",
         "🌈")

    if need_image():
        src = st.session_state.image

        # OpenCV stores channels in BGR order
        blue, green, red = cv2.split(src)

        st.markdown("### Individual colour channels")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**🔴 Red Channel**")
            st.image(red, clamp=True, use_container_width=True)

        with c2:
            st.markdown("**🟢 Green Channel**")
            st.image(green, clamp=True, use_container_width=True)

        with c3:
            st.markdown("**🔵 Blue Channel**")
            st.image(blue, clamp=True, use_container_width=True)

        st.markdown("### Isolated colour images")

        channel = st.selectbox(
            "Choose a channel",
            ["Red", "Green", "Blue"]
        )

        if channel == "Red":
            result = cv2.merge([
                np.zeros_like(red),
                np.zeros_like(green),
                red
            ])
        elif channel == "Green":
            result = cv2.merge([
                np.zeros_like(blue),
                green,
                np.zeros_like(red)
            ])
        else:
            result = cv2.merge([
                blue,
                np.zeros_like(green),
                np.zeros_like(red)
            ])

        display_pair(src, result, "Original Image", channel + " Channel")

        if st.button("Save RGB result"):
            set_result(result, channel + " Channel")
            st.success("Result saved!")

        st.download_button(
            "⬇️ Download RGB result",
            image_download(result),
            "rgb_channel.png",
            "image/png"
        )

elif page == "📐 Image Resizing & Interpolation":
    hero(
        "Image Resizing & Interpolation",
        "Resize images and compare how different interpolation methods calculate new pixels.",
        "📐"
    )

    if need_image():
        src = st.session_state.image
        h, w = src.shape[:2]

        st.markdown("### Choose new dimensions")

        scale = st.slider("Resize scale", 0.25, 2.0, 1.0, 0.25)

        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        st.write(f"Original: {w} × {h} pixels")
        st.write(f"New size: {new_w} × {new_h} pixels")

        method = st.selectbox(
            "Interpolation method",
            ["Nearest Neighbour", "Bilinear", "Bicubic"]
        )

        methods = {
            "Nearest Neighbour": cv2.INTER_NEAREST,
            "Bilinear": cv2.INTER_LINEAR,
            "Bicubic": cv2.INTER_CUBIC
        }

        result = cv2.resize(
            src,
            (new_w, new_h),
            interpolation=methods[method]
        )

        display_pair(src, result, "Original Image", method)

        st.markdown("### Resize information")
        st.write(f"Original dimensions: {w} × {h}")
        st.write(f"New dimensions: {new_w} × {new_h}")
        st.write(f"Interpolation: {method}")

        if st.button("Save resized image"):
            set_result(result, "Resized - " + method)
            st.success("Resized image saved!")

        st.download_button(
            "⬇️ Download resized image",
            image_download(result),
            "resized_image.png",
            "image/png"
        )

elif page == "📐 Image Resizing & Interpolation":
    hero(
        "Image Resizing & Interpolation",
        "Resize images and compare how different interpolation methods calculate new pixels.",
        "📐"
    )

    if need_image():
        src = st.session_state.image
        h, w = src.shape[:2]

        st.markdown("### Choose new dimensions")

        scale = st.slider("Resize scale", 0.25, 2.0, 1.0, 0.25)

        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        st.write(f"Original: {w} × {h} pixels")
        st.write(f"New size: {new_w} × {new_h} pixels")

        method = st.selectbox(
            "Interpolation method",
            ["Nearest Neighbour", "Bilinear", "Bicubic"]
        )

        methods = {
            "Nearest Neighbour": cv2.INTER_NEAREST,
            "Bilinear": cv2.INTER_LINEAR,
            "Bicubic": cv2.INTER_CUBIC
        }

        result = cv2.resize(
            src,
            (new_w, new_h),
            interpolation=methods[method]
        )

        display_pair(src, result, "Original Image", method)

        st.markdown("### Resize information")
        st.write(f"Original dimensions: {w} × {h}")
        st.write(f"New dimensions: {new_w} × {new_h}")
        st.write(f"Interpolation: {method}")

        if st.button("Save resized image"):
            set_result(result, "Resized - " + method)
            st.success("Resized image saved!")

        st.download_button(
            "⬇️ Download resized image",
            image_download(result),
            "resized_image.png",
            "image/png"
        )

elif page == "🔬 Morphological Operations":
    hero(
        "Morphological Operations",
        "Explore how mathematical operations change shapes in images.",
        "🔬"
    )

    if need_image():
        gray = cv2.cvtColor(
            st.session_state.image,
            cv2.COLOR_BGR2GRAY
        )

        threshold = st.slider(
            "Threshold value", 0, 255, 127
        )

        _, binary = cv2.threshold(
            gray, threshold, 255, cv2.THRESH_BINARY
        )

        operation = st.selectbox(
            "Choose operation",
            ["Erosion", "Dilation", "Opening", "Closing"]
        )

        size = st.slider(
            "Kernel size", 3, 15, 3, step=2
        )

        kernel = np.ones((size, size), np.uint8)

        if operation == "Erosion":
            result = cv2.erode(binary, kernel)
        elif operation == "Dilation":
            result = cv2.dilate(binary, kernel)
        elif operation == "Opening":
            result = cv2.morphologyEx(
                binary, cv2.MORPH_OPEN, kernel
            )
        else:
            result = cv2.morphologyEx(
                binary, cv2.MORPH_CLOSE, kernel
            )

        display_pair(
            binary, result, "Binary Image", operation
        )

        if st.button("Save morphological result"):
            set_result(result, operation)
            st.success("Result saved!")

        st.download_button(
            "Download result",
            image_download(result),
            "morphology.png",
            "image/png"
        )

elif page == "⚫ Image Thresholding":
    hero(
        "Image Thresholding",
        "Convert images into binary black-and-white images.",
        "⚫"
    )

    if need_image():
        gray = cv2.cvtColor(
            st.session_state.image,
            cv2.COLOR_BGR2GRAY
        )

        method = st.selectbox(
            "Choose thresholding method",
            [
                "Binary",
                "Binary Inverse",
                "Truncate",
                "To Zero",
                "Adaptive Threshold",
                "Otsu Threshold"
            ]
        )

        threshold = st.slider(
            "Threshold value", 0, 255, 127
        )

        if method == "Binary":
            _, result = cv2.threshold(
                gray, threshold, 255, cv2.THRESH_BINARY
            )

        elif method == "Binary Inverse":
            _, result = cv2.threshold(
                gray, threshold, 255, cv2.THRESH_BINARY_INV
            )

        elif method == "Truncate":
            _, result = cv2.threshold(
                gray, threshold, 255, cv2.THRESH_TRUNC
            )

        elif method == "To Zero":
            _, result = cv2.threshold(
                gray, threshold, 255, cv2.THRESH_TOZERO
            )

        elif method == "Adaptive Threshold":
            result = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )

        else:
            _, result = cv2.threshold(
                gray, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

        display_pair(gray, result, "Grayscale Image", method)

        if st.button("Save threshold result"):
            set_result(result, method)
            st.success("Result saved!")

        st.download_button(
            "Download threshold image",
            image_download(result),
            "threshold.png",
            "image/png"
        )

elif page == "🧩 Image Segmentation":
    hero(
        "Image Segmentation",
        "Divide an image into different colour regions using K-means clustering.",
        "🧩"
    )

    if need_image():
        image = st.session_state.image

        clusters = st.slider(
            "Number of colour segments",
            min_value=2,
            max_value=8,
            value=3
        )

        if st.button("Run Image Segmentation"):
            height, width = image.shape[:2]

            scale = min(1.0, 250 / max(height, width))

            small = cv2.resize(
                image,
                (max(1, int(width * scale)),
                 max(1, int(height * scale)))
            )

            pixels = np.float32(
                small.reshape((-1, 3))
            )

            criteria = (
                cv2.TERM_CRITERIA_EPS +
                cv2.TERM_CRITERIA_MAX_ITER,
                100,
                0.2
            )

            _, labels, centers = cv2.kmeans(
                pixels,
                clusters,
                None,
                criteria,
                10,
                cv2.KMEANS_PP_CENTERS
            )

            centers = np.uint8(centers)
            segmented = centers[labels.flatten()]
            segmented = segmented.reshape(small.shape)

            segmented = cv2.resize(
                segmented, (width, height)
            )

            display_pair(
                image,
                segmented,
                "Original Image",
                "Segmented Image"
            )

            set_result(segmented, "Image Segmentation")
            st.success("Image segmentation completed!")

            st.download_button(
                "Download segmented image",
                image_download(segmented),
                "segmented_image.png",
                "image/png"
            )

elif page == "📄 Experiment Report Generator":
    hero(
        "Experiment Report Generator",
        "Create a report of your image-processing experiment.",
        "📄"
    )

    student_name = st.text_input(
        "Student Name",
        placeholder="Enter your name"
    )

    experiment_name = st.text_input(
        "Experiment Title",
        value="Interactive Image Processing and Object Detection System"
    )

    objective = st.text_area(
        "Objective",
        value="To understand image processing using matrix operations, filters and computer vision techniques."
    )

    method = st.text_area(
        "Method / Procedure",
        value="1. Upload an image.\n2. Convert it into a numerical matrix.\n3. Apply image processing operations.\n4. Observe and compare the results."
    )

    observations = st.text_area(
        "Observations",
        placeholder="Write what you observed during the experiment."
    )

    conclusion = st.text_area(
        "Conclusion",
        placeholder="Write the conclusion of your experiment."
    )

    if st.button("Generate Experiment Report"):
        report = f"""
SMART IMAGE LAB
EXPERIMENT REPORT

Student Name: {student_name}

Experiment Title:
{experiment_name}

Objective:
{objective}

Method / Procedure:
{method}

Observations:
{observations}

Conclusion:
{conclusion}

Project Topic:
Interactive Image Processing and Object Detection System
"""

        st.success("Your report is ready!")

        st.download_button(
            "Download Experiment Report",
            report,
            "SMART_IMAGE_LAB_Report.txt",
            "text/plain"
        )

elif page == "🎮 Fun Zone":
    hero(
        "Fun Zone",
        "Learn computer vision through fun interactive games!",
        "🎮"
    )

    game = st.selectbox(
        "Choose a game",
        [
        
            "Pixel Bomb Defuser",
            "Mystery Detective",
            "Treasure Escape",
            "Pixel Detective"
        ]
    )

    st.markdown("---")

   
    
    # GAME 1: PIXEL BOMB DEFUSER
    if game == "Pixel Bomb Defuser":
        st.subheader("💣 Pixel Bomb Defuser")
        st.write("Solve the colour riddles and win amazing rewards!")

        clue_bank = {
            "Red": [
                "I am the colour of Mars.",
                "I am the shade of a ruby.",
                "I tell vehicles to stop.",
                "I am found in ripe cherries.",
                "I represent passion and courage.",
                "I am the colour of a fire engine.",
                "I am often used to represent a heart.",
                "I am the colour of many strawberries."
            ],
            "Blue": [
                "I stretch across a cloudless sky.",
                "I am associated with calmness and trust.",
                "I am the colour of a sapphire.",
                "I appear in some peacock feathers.",
                "I am found in deep ocean imagery.",
                "I am associated with winter.",
                "I am often linked with intelligence.",
                "I am the colour of forget-me-not flowers."
            ],
            "Green": [
                "I dominate landscapes filled with leaves.",
                "I represent renewal and nature.",
                "I am the colour of emeralds.",
                "I tell vehicles they can go.",
                "I am linked with chlorophyll.",
                "I often represent environmental awareness.",
                "I symbolise growth and fresh beginnings.",
                "I cover the canopies of many trees."
            ],
            "Yellow": [
                "I am associated with the Sun.",
                "I am the colour of a ripe banana.",
                "I appear in sunflower petals.",
                "I am often used to communicate caution.",
                "I am associated with gold.",
                "I am linked with happiness and optimism.",
                "I am the colour of a lemon.",
                "I represent brightness and light."
            ]
        }

        colours = {
            "Red": "🔴",
            "Blue": "🔵",
            "Green": "🟢",
            "Yellow": "🟡"
        }

        def create_bomb_challenge():
            secret = [
                random.choice(list(colours.keys()))
                for _ in range(3)
            ]
            clues = [
                random.choice(clue_bank[c])
                for c in secret
            ]
            return secret, clues

        if (
            "bomb_code" not in st.session_state
            or "bomb_clues" not in st.session_state
        ):
            (
                st.session_state.bomb_code,
                st.session_state.bomb_clues
            ) = create_bomb_challenge()

            st.session_state.bomb_level = 1
            st.session_state.bomb_coins = 0
            st.session_state.bomb_victory = False
            st.session_state.bomb_gift_open = False

        if "bomb_coins" not in st.session_state:
            st.session_state.bomb_coins = 0

        if "bomb_victory" not in st.session_state:
            st.session_state.bomb_victory = False

        if "bomb_gift_open" not in st.session_state:
            st.session_state.bomb_gift_open = False

        level = st.session_state.bomb_level

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.metric("🏆 Level", f"{level} / 3")

        with col2:
            st.metric("🪙 Total Coins", st.session_state.bomb_coins)

        st.progress(level / 3)

        # ACTIVE GAME
        if not st.session_state.bomb_victory:
            st.markdown("### 🕵️ Solve the three colour riddles")

            for i, clue in enumerate(
                st.session_state.bomb_clues, start=1
            ):
                st.info(f"Position {i}: {clue}")

            if st.button("💡 Get More Clues", key="bomb_more_clues"):
                st.session_state.bomb_clues = [
                    random.choice(clue_bank[c])
                    for c in st.session_state.bomb_code
                ]
                st.rerun()

            st.caption(
                "You can request more clues and make unlimited guesses!"
            )

            st.markdown("### 🔐 Enter your secret colour code")

            guesses = [
                st.selectbox(
                    f"Choose colour {i + 1}",
                    list(colours.keys()),
                    key=f"bomb_guess_{i}"
                )
                for i in range(3)
            ]

            if st.button("🔓 Defuse Bomb!", key="bomb_submit"):
                secret = st.session_state.bomb_code

                correct_positions = sum(
                    guesses[i] == secret[i]
                    for i in range(3)
                )

                if guesses == secret:
                    st.session_state.bomb_victory = True
                    st.session_state.bomb_coins += level * 100
                    st.rerun()
                else:
                    st.warning(
                        f"Not quite! {correct_positions} colours "
                        "are in the correct positions. Try again!"
                    )

        # LEVEL VICTORY CELEBRATION
        if st.session_state.bomb_victory:
            st.balloons()

            st.markdown(
                """
                <div style="
                    text-align:center;
                    padding:25px;
                    border-radius:20px;
                    background:linear-gradient(120deg,#ffe6f2,#e6e6ff,#d9fff0);
                    color:#45245f;
                ">
                    <h1>🎉 LEVEL COMPLETED! 🎉</h1>
                    <h2>🌟 Amazing Work! 🌟</h2>
                    <h3>🪙 You earned coins!</h3>
                    <p>Your colour detective skills are excellent!</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.success(
                f"You earned {level * 100} coins! "
                f"Total: {st.session_state.bomb_coins} coins."
            )

            if level == 1:
                st.markdown("## 🎊 Level 1 Victory Party!")
                st.write("🎈 🎉 🌸 ✨ 🎊 🌷")

                if st.button("➡️ Continue to Level 2"):
                    (
                        st.session_state.bomb_code,
                        st.session_state.bomb_clues
                    ) = create_bomb_challenge()

                    st.session_state.bomb_level = 2
                    st.session_state.bomb_victory = False
                    st.rerun()

            elif level == 2:
                st.markdown("## 🎉 Level 2 Super Party!")
                st.write("🎊 🎈 🪙 🌺 🎁 ✨ 🎉")

                if st.button("➡️ Continue to Level 3"):
                    (
                        st.session_state.bomb_code,
                        st.session_state.bomb_clues
                    ) = create_bomb_challenge()

                    st.session_state.bomb_level = 3
                    st.session_state.bomb_victory = False
                    st.rerun()

            elif level == 3:
                st.markdown("# 🏆 GRAND FINALE! 🏆")
                st.write("You have completed all three levels!")

                if not st.session_state.bomb_gift_open:
                    st.markdown(
                        """
                        <div style="text-align:center;padding:20px;">
                            <div style="font-size:110px;">🎁</div>
                            <h2 style="color:#d63384;">
                                Your Mystery Gift is Waiting!
                            </h2>
                            <p>Click below to open your special reward!</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    if st.button("🎁 OPEN MY GIFT BOX!"):
                        st.session_state.bomb_gift_open = True
                        st.rerun()

                if st.session_state.bomb_gift_open:
                    st.balloons()

                    st.markdown(
                        """
                        <style>
                        .party {
                            position: relative;
                            overflow: hidden;
                            height: 220px;
                            border-radius: 20px;
                            background: linear-gradient(
                                120deg, #ffe0f0, #e2ddff, #d8fff0
                            );
                        }
                        .party span {
                            position: absolute;
                            top: -40px;
                            font-size: 30px;
                            animation: fall 4s linear infinite;
                        }
                        @keyframes fall {
                            0% { transform: translateY(-30px) rotate(0deg); }
                            100% { transform: translateY(280px) rotate(360deg); }
                        }
                        </style>
                        <div class="party">
                            <span style="left:5%;animation-delay:0s">🌸</span>
                            <span style="left:15%;animation-delay:1s">🎊</span>
                            <span style="left:25%;animation-delay:0.5s">🌺</span>
                            <span style="left:35%;animation-delay:1.5s">✨</span>
                            <span style="left:45%;animation-delay:0.2s">🎉</span>
                            <span style="left:55%;animation-delay:1.2s">🌷</span>
                            <span style="left:65%;animation-delay:0.7s">🎊</span>
                            <span style="left:75%;animation-delay:1.7s">🌼</span>
                            <span style="left:85%;animation-delay:0.4s">✨</span>
                            <span style="left:95%;animation-delay:1.4s">🌸</span>
                        </div>
                        <div style="
                            text-align:center;
                            padding:25px;
                            background:linear-gradient(120deg,#fff0f7,#fff9dc);
                            border-radius:20px;
                            color:#8a2870;
                        ">
                            <div style="font-size:90px;">💐🎁💐</div>
                            <h1>YOU DID IT!</h1>
                            <h2>🌈 THE GRAND CHAMPION! 🌈</h2>
                            <h3>🎊 Congratulations! 🎊</h3>
                            <p>You completed all 3 levels!</p>
                            <h2>🌸🌺🌷🌼🌻</h2>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.success(
                        f"Final coin collection: "
                        f"{st.session_state.bomb_coins} 🪙"
                    )

                    if st.button("🔄 Play Again"):
                        (
                            st.session_state.bomb_code,
                            st.session_state.bomb_clues
                        ) = create_bomb_challenge()

                        st.session_state.bomb_level = 1
                        st.session_state.bomb_coins = 0
                        st.session_state.bomb_victory = False
                        st.session_state.bomb_gift_open = False
                        st.rerun()


  
    
    # GAME 2: MYSTERY DETECTIVE
    elif game == "Mystery Detective":
        st.subheader("🕵️ THE MYSTERY DETECTIVE")
        st.write("Five mysterious rooms. Five puzzles. One legendary treasure!")

        rooms = {
            1: {
                "name": "The Forgotten Library",
                "scene": "📚 🕯️ 🗝️ 📜",
                "story": "A secret message is hidden inside an old library.",
                "question": "I have pages but I am not a tree. I have a spine but no bones. What am I?",
                "options": ["A Book", "A Clock", "A Mirror", "A Window"],
                "answer": "A Book",
                "hint": "You can read me!"
            },
            2: {
                "name": "The Ancient Temple",
                "scene": "🏛️ 🗿 🔐 💎",
                "story": "An ancient stone door is blocking your path.",
                "question": "Find the missing number: 2, 4, 8, 16, ?",
                "options": ["18", "24", "32", "36"],
                "answer": "32",
                "hint": "Each number is multiplied by 2."
            },
            3: {
                "name": "The Secret Laboratory",
                "scene": "🧪 🔬 ⚗️ 🧬",
                "story": "A scientist left a mysterious code behind.",
                "question": "Which one does NOT belong?",
                "options": ["Microscope", "Telescope", "Binoculars", "Banana"],
                "answer": "Banana",
                "hint": "Three are instruments used for viewing things."
            },
            4: {
                "name": "The Haunted Mansion",
                "scene": "🏚️ 👻 🕰️ 🕸️",
                "story": "A locked room contains a strange riddle.",
                "question": "What has hands but cannot clap?",
                "options": ["A Robot", "A Clock", "A Statue", "A Painting"],
                "answer": "A Clock",
                "hint": "Look at the object that tells time."
            },
            5: {
                "name": "The Dragon's Treasure Room",
                "scene": "🐉 💰 👑 💎",
                "story": "The final treasure is protected by one last puzzle!",
                "question": "I have keys but no locks. I have space but no room. You can enter, but cannot go outside. What am I?",
                "options": ["A Keyboard", "A Treasure Chest", "A Map", "A Door"],
                "answer": "A Keyboard",
                "hint": "You use me to type on a computer."
            }
        }

        if "mystery_room" not in st.session_state:
            st.session_state.mystery_room = 1
            st.session_state.mystery_coins = 0
            st.session_state.mystery_solved = False
            st.session_state.mystery_gift = False
            st.session_state.mystery_round_id = 1

        room_number = st.session_state.mystery_room
        room = rooms[room_number]

        # GAME PROGRESS
        col1, col2 = st.columns(2)

        with col1:
            st.metric("🚪 Mystery Room", f"{room_number}/5")

        with col2:
            st.metric("🪙 Treasure Coins", st.session_state.mystery_coins)

        st.progress(room_number / 5)

        st.markdown("---")

        st.markdown(
            f"""
            <div style="
                text-align:center;
                padding:22px;
                border-radius:20px;
                background:linear-gradient(120deg,#172554,#312e81,#581c87);
                color:white;">
                <h1>🔍 {room['name']}</h1>
                <div style="font-size:55px">{room['scene']}</div>
                <p>{room['story']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # PUZZLE
        if not st.session_state.mystery_solved:

            st.markdown("### 🧩 Solve the Mystery")

            st.info(room["question"])

            if st.button("💡 Reveal a Hint"):
                st.warning("Detective Hint: " + room["hint"])

            answer = st.radio(
                "Choose your answer:",
                room["options"],
                key=f"mystery_answer_{room_number}_{st.session_state.mystery_round_id}"
            )

            if st.button("🔐 Unlock the Mystery Door"):
                if answer == room["answer"]:
                    st.session_state.mystery_solved = True
                    st.session_state.mystery_coins += 100
                    st.rerun()
                else:
                    st.error(
                        "❌ That's not correct! The mystery is still locked. Try again!"
                    )

        # ROOM COMPLETED
        else:
            st.balloons()

            st.markdown(
                f"""
                <div style="
                    text-align:center;
                    padding:25px;
                    border-radius:20px;
                    background:linear-gradient(120deg,#dcfce7,#fef3c7,#fce7f3);
                    color:#43306b;">
                    <h1>🎉 MYSTERY SOLVED! 🎉</h1>
                    <h2>🔓 Room {room_number} Unlocked!</h2>
                    <h2>🪙 +100 COINS!</h2>
                    <h3>🌟 Excellent Detective Work! 🌟</h3>
                    <div style="font-size:40px">🎊 🎈 🌸 🎊</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if room_number < 5:

                if st.button("➡️ Enter Next Mystery Room"):
                    st.session_state.mystery_room += 1
                    st.session_state.mystery_solved = False
                    st.session_state.mystery_round_id += 1
                    st.rerun()

            else:
                st.markdown("# 🏆 YOU SOLVED ALL FIVE MYSTERIES!")

                if not st.session_state.mystery_gift:

                    st.markdown(
                        """
                        <div style="text-align:center;padding:20px;">
                            <div style="font-size:110px;">🎁</div>
                            <h2>THE LEGENDARY TREASURE IS YOURS!</h2>
                            <p>Open the final mystery gift!</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    if st.button("🎁 OPEN THE GRAND TREASURE!"):
                        st.session_state.mystery_gift = True
                        st.rerun()

                if st.session_state.mystery_gift:
                    st.balloons()

                    st.markdown(
                        """
                        <div style="
                            text-align:center;
                            padding:30px;
                            border-radius:25px;
                            background:linear-gradient(120deg,#fff1c1,#ffd6e7,#d9e8ff);
                            color:#853b79;">
                            <h1>🎊 SURPRISE! 🎊</h1>
                            <div style="font-size:85px;">💎 👑 💐</div>
                            <h1>THE LEGENDARY DETECTIVE!</h1>
                            <h2>🏆 YOU ARE THE CHAMPION! 🏆</h2>
                            <h2>🎉🎈🌸🎊🌺🎁</h2>
                            <p>You conquered all five mystery rooms!</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.success(
                        f"Your final treasure: "
                        f"{st.session_state.mystery_coins} 🪙 coins!"
                    )

                    if st.button("🔄 Start a New Adventure"):
                        st.session_state.mystery_room = 1
                        st.session_state.mystery_coins = 0
                        st.session_state.mystery_solved = False
                        st.session_state.mystery_gift = False
                        st.session_state.mystery_round_id += 1
                        st.rerun()


    
    # GAME 3: TREASURE ESCAPE
    elif game == "Treasure Escape":
        st.subheader("🏝️ THE TREASURE ESCAPE")
        st.write("Solve five puzzles, collect treasure and escape the mysterious island!")

        rooms = [
            {
                "name": "🌴 The Jungle Gate",
                "story": "You are trapped inside a mysterious jungle. The gate opens only when you solve this puzzle.",
                "question": "I have hands but cannot touch. I have a face but cannot smile. What am I?",
                "options": ["A Clock", "A Tree", "A Mirror", "A Robot"],
                "answer": "A Clock",
                "hint": "You use me to know the time."
            },
            {
                "name": "🗝️ The Secret Cave",
                "story": "A locked cave blocks your path. Find the correct answer to unlock it!",
                "question": "What comes next in this sequence: 3, 6, 12, 24, __?",
                "options": ["30", "36", "48", "42"],
                "answer": "48",
                "hint": "Each number is multiplied by 2."
            },
            {
                "name": "🌊 The Water Bridge",
                "story": "A magical bridge appears only when you answer its question.",
                "question": "Which one does NOT belong?",
                "options": ["Apple", "Mango", "Carrot", "Banana"],
                "answer": "Carrot",
                "hint": "Three are fruits."
            },
            {
                "name": "🏰 The Ancient Castle",
                "story": "The castle door has a strange puzzle written on it.",
                "question": "I am full of keys but cannot open any door. What am I?",
                "options": ["A Keyboard", "A Lock", "A Keychain", "A Treasure Box"],
                "answer": "A Keyboard",
                "hint": "You use me with a computer."
            },
            {
                "name": "💎 The Treasure Chamber",
                "story": "You found the treasure chamber! Solve the final puzzle to escape with the treasure.",
                "question": "What has cities but no houses, forests but no trees, and rivers but no water?",
                "options": ["A Painting", "A Map", "A Book", "A Photograph"],
                "answer": "A Map",
                "hint": "You use me to find places."
            }
        ]

        if "escape_room" not in st.session_state:
            st.session_state.escape_room = 0
            st.session_state.escape_coins = 0
            st.session_state.escape_solved = []
            st.session_state.escape_finished = False

        if not st.session_state.escape_finished:
            level = st.session_state.escape_room
            room = rooms[level]

            st.progress((level) / 5)

            st.markdown(f"### Stage {level + 1} of 5")
            st.markdown(f"## {room['name']}")
            st.info(room["story"])

            st.markdown("### 🧩 Solve the Puzzle")
            st.write(room["question"])

            answer = st.radio(
                "Choose your answer:",
                room["options"],
                key=f"escape_answer_{level}"
            )

            col1, col2 = st.columns(2)

            with col1:
                if st.button("💡 Get a Hint", key=f"escape_hint_{level}"):
                    st.warning(room["hint"])

            with col2:
                if st.button("🔓 Unlock the Door", key=f"escape_check_{level}"):
                    if answer == room["answer"]:
                        if level not in st.session_state.escape_solved:
                            st.session_state.escape_solved.append(level)
                            st.session_state.escape_coins += 100

                        st.success("🎉 Correct! You unlocked the next stage!")
                        st.balloons()

                        if level == 4:
                            st.session_state.escape_finished = True
                        else:
                            st.session_state.escape_room += 1

                        st.rerun()
                    else:
                        st.error("Not quite! Try again. You can use a hint.")

            st.divider()
            st.metric("🪙 Treasure Coins", st.session_state.escape_coins)
            st.write(f"🔐 Rooms unlocked: {len(st.session_state.escape_solved)}/5")

        else:
            st.balloons()
            st.snow()

            st.markdown("# 🏆 YOU ESCAPED!")
            st.markdown("## 💎 THE TREASURE IS YOURS!")
            st.success("You solved every puzzle and escaped the mysterious island!")

            st.markdown("### 🎁 Your Treasure Chest")
            st.markdown("# 💰 💎 👑 💰")
            st.metric("Total Coins Collected", st.session_state.escape_coins)

            st.write("🌟 Explorer Badge Unlocked!")
            st.write("🏅 Puzzle Master Badge Unlocked!")
            st.write("👑 Treasure Champion Badge Unlocked!")

            if st.button("🔄 Play Treasure Escape Again"):
                for key in [
                    "escape_room",
                    "escape_coins",
                    "escape_solved",
                    "escape_finished"
                ]:
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()

    # GAME 4: PIXEL DETECTIVE
    elif game == "Pixel Detective":
        st.subheader("🎯 Pixel Detective Challenge")
        st.write("Identify the hidden object from its pixelated image!")

        objects = {
            "🍎": "Apple",
            "🚗": "Car",
            "🐱": "Cat",
            "🏠": "House",
            "🌳": "Tree",
            "⚽": "Ball"
        }

        if "detective_object" not in st.session_state:
            st.session_state.detective_object = random.choice(
                list(objects.keys())
            )
            st.session_state.detective_score = 0
            st.session_state.detective_round = 1

        st.markdown(
            f"<div style='font-size:90px;text-align:center;"
            f"filter:blur(3px);padding:25px'>"
            f"{st.session_state.detective_object}</div>",
            unsafe_allow_html=True
        )

        st.write(
            f"Round: {st.session_state.detective_round} | "
            f"Score: {st.session_state.detective_score}"
        )

        guess = st.selectbox(
            "What is the hidden object?",
            ["Choose an answer"] + list(objects.values())
        )

        if st.button("Submit Guess"):
            correct_answer = objects[
                st.session_state.detective_object
            ]

            if guess == correct_answer:
                st.session_state.detective_score += 10
                st.success("Correct! You earned 10 points!")
            else:
                st.error(f"Not quite! It was a {correct_answer}.")

        if st.button("Next Round"):
            st.session_state.detective_object = random.choice(
                list(objects.keys())
            )
            st.session_state.detective_round += 1
            st.rerun()

        if st.button("Restart Challenge"):
            st.session_state.detective_object = random.choice(
                list(objects.keys())
            )
            st.session_state.detective_score = 0
            st.session_state.detective_round = 1
            st.rerun()
def feature_image(upload):
    if upload is None:
        return None
    return np.array(Image.open(upload).convert("RGB"))


def save_feature_history(name):
    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.append(name)



if page == "🤖 Live Object Detection":
    hero(
        "AI Live Object Detection",
        "Upload an image and let AI recognise objects!",
        "🤖"
    )

    upload = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="ai_object_upload"
    )

    if upload:
        image = feature_image(upload)

        st.image(
            image,
            caption="Your uploaded image",
            use_container_width=True
        )

        if st.button("🔍 Detect Objects"):
            with st.spinner("AI is detecting objects..."):
                try:
                    model = load_yolo_model()
                    results = model(image)

                    detected_image = results[0].plot()
                    detected_image = cv2.cvtColor(
                        detected_image,
                        cv2.COLOR_BGR2RGB
                    )

                    st.image(
                        detected_image,
                        caption="AI Detection Result",
                        use_container_width=True
                    )

                    boxes = results[0].boxes

                    if boxes is not None and len(boxes) > 0:
                        st.subheader("Objects Found")

                        for box in boxes:
                            object_id = int(box.cls[0])
                            confidence = float(box.conf[0]) * 100
                            object_name = results[0].names[object_id]

                            st.write(
                                f"✅ {object_name} — {confidence:.1f}%"
                            )

                        save_feature_history("AI Object Detection")

                    else:
                        st.info("No objects detected.")

                except Exception as error:
                    st.error(f"Detection error: {error}")

        if page == "🤖 Live Object Detection":
          hero(
        "Live Object & Shape Detection",
        "Detect objects and highlight their shapes using OpenCV.",
        "🤖"
    )

    upload = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="opencv_object_upload"
    )

    if upload:
        image = feature_image(upload)
        st.image(image, caption="Original Image", use_container_width=True)

        if st.button("🔍 Detect Objects", key="opencv_detect_objects_btn"):
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 50, 150)

            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            result = image.copy()
            count = 0

            for contour in contours:
                area = cv2.contourArea(contour)

                if area > 500:
                    x, y, w, h = cv2.boundingRect(contour)
                    cv2.rectangle(
                        result, (x, y), (x + w, y + h), (0, 255, 0), 2
                    )
                    count += 1

            st.image(
                result,
                caption="Detected Shapes and Object Regions",
                use_container_width=True
            )
            st.success(f"Detected {count} object-shaped regions.")
            st.info(
                "This OpenCV method detects visible shapes and regions. "
                "It does not identify object names such as bottle or phone."
            )

            save_feature_history("OpenCV Object Detection")
                   
st.markdown("---")
st.markdown("<div style='text-align:center;color:#687795;padding:8px'>SMART IMAGE LAB • Learn the pixels. Understand the math. Explore computer vision.</div>",unsafe_allow_html=True)
