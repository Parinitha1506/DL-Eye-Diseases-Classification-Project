
import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import plotly.express as px
from streamlit_option_menu import option_menu
import pandas as pd
import os

# -----------------
# PAGE
# -----------------

st.set_page_config(
    page_title="EyeVision AI",
    page_icon="👁",
    layout="wide"
)

# -----------------
# CSS
# -----------------

st.markdown("""
<style>

[data-testid="stAppViewContainer"]{

background:
linear-gradient(
rgba(0,0,0,.65),
rgba(0,0,0,.80)
),

url("https://images.unsplash.com/photo-1516549655169-df83a0774514");

background-size:cover;
background-position:center;

}

[data-testid="stSidebar"]{

background:
rgba(0,0,0,.75);

}

html,
body,
div,
span,
label,
p,
h1,
h2,
h3,
h4,
h5,
h6{

color:white !important;

}

.glass{

background:
rgba(255,255,255,.10);

padding:25px;

border-radius:20px;

}

.title{

font-size:56px;

font-weight:bold;

text-align:center;

}

.result{

font-size:34px;

font-weight:bold;

color:#00ffd0 !important;

text-align:center;

}

.stButton button{

width:100%;

height:55px;

border-radius:12px;

background:
linear-gradient(
90deg,
#00c6ff,
#0072ff
);

color:white;

}

</style>
""",
unsafe_allow_html=True)

# -----------------
# MODEL
# -----------------

@st.cache_resource
def load_model():

    paths=[

        "eye_model_final.h5",

        "model/eye_model_final.h5",

        "models/eye_model_final.h5"

    ]

    for p in paths:

        if os.path.exists(p):

            try:

                model=tf.keras.models.load_model(

                    p,

                    compile=False

                )

                return model

            except Exception as e:

                st.error(
                    f"Model Error:\n{e}"
                )

                return None

    return None


model=load_model()

classes=[

"Cataract",

"Diabetic Retinopathy",

"Glaucoma",

"Normal"

]

# -----------------
# HISTORY
# -----------------

if "history" not in st.session_state:

    st.session_state.history=[]

# -----------------
# SIDEBAR
# -----------------

with st.sidebar:

    selected=option_menu(

        "👁 EyeVision AI",

        [

            "Home",

            "Predict",

            "History",

            "About"

        ],

        icons=[

            "house",

            "eye",

            "clock",

            "info"

        ]

    )

# -----------------
# HOME
# -----------------

if selected=="Home":

    st.markdown(

"""
<div class='title'>

👁 EyeVision AI

</div>
""",

unsafe_allow_html=True

)

    st.markdown(

"""
<div class='glass'>

### AI Powered Eye Disease Detection

✔ Cataract

✔ Diabetic Retinopathy

✔ Glaucoma

✔ Normal

✔ Instant Prediction

✔ AI Dashboard

</div>
""",

unsafe_allow_html=True

)

# -----------------
# PREDICT
# -----------------

elif selected=="Predict":

    st.title(
        "🧠 Eye Disease Detection"
    )

    if model is None:

        st.error(
"""
Model could not load.

Install:

pip install tensorflow==2.15
"""
)

    else:

        file=st.file_uploader(

            "Upload Eye Image",

            type=[
                "jpg",
                "jpeg",
                "png"
            ]

        )

        if file:

            img=Image.open(
                file
            ).convert(
                "RGB"
            )

            col1,col2=st.columns(2)

            with col1:

                st.image(
                    img,
                    use_container_width=True
                )

            arr=np.array(

                img.resize(
                    (224,224)
                )

            )

            arr=arr.astype(
                np.float32
            )/255

            arr=np.expand_dims(
                arr,
                axis=0
            )

            if st.button(
                "🔍 Analyze Eye"
            ):

                pred=model.predict(
                    arr,
                    verbose=0
                )

                idx=np.argmax(
                    pred[0]
                )

                conf=float(
                    np.max(
                        pred[0]
                    )
                )*100

                disease=classes[idx]

                st.session_state.history.append({

                    "Disease":
                    disease,

                    "Confidence":
                    f"{conf:.2f}%"

                })

                with col2:

                    st.markdown(

f"""
<div class='glass'>

<p class='result'>

{disease}

</p>

</div>
""",

unsafe_allow_html=True

)

                    st.metric(

                        "Confidence",

                        f"{conf:.2f}%"

                    )

                    st.progress(
                        int(conf)
                    )

                    chart=pd.DataFrame({

                        "Class":
                        classes,

                        "Score":
                        pred[0]*100

                    })

                    fig=px.bar(

                        chart,

                        x="Class",

                        y="Score",

                        color="Class"

                    )

                    st.plotly_chart(

                        fig,

                        use_container_width=True

                    )

# -----------------
# HISTORY
# -----------------

elif selected=="History":

    st.title(
        "📈 History"
    )

    if st.session_state.history:

        st.dataframe(

            pd.DataFrame(

                st.session_state.history

            ),

            use_container_width=True

        )

    else:

        st.info(
            "No prediction history"
        )

# -----------------
# ABOUT
# -----------------

else:

    st.title(
        "About"
    )

    st.write("""

TensorFlow

Streamlit

CNN

Plotly

Eye Disease Detection

""")

