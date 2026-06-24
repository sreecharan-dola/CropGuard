import torch
from pandas.core.internals.blocks import new_block

from engine import CNN_ResBlock
from torchvision import transforms
import csv
import streamlit as st
import os
from PIL import Image


transform = transforms.ToTensor()


st.set_page_config(layout = 'wide')
st.markdown("""<h1 style = "color :#111827 ;">Crop<span style = "color: green;"; >Guard🛡️</span></h1>""", unsafe_allow_html=True)
st.markdown("AI-Powered crop disease detection & Treatment assistant")


crops = ['Wheat','Corn','Rice','Sugarcane','Cotton','Tomato','Potato']
with st.container(border = True):
    crop = st.selectbox('1.SELECT CROP TYPE', crops, index = None, placeholder='🌿Crop')
    st.write("")
    img = st.file_uploader('2.UPLOAD LEAF IMAGE', type=['jpg', 'jpeg', 'png'])

    _,middle,_ = st.columns([2,1,1.5])
    with middle:
        status = st.button('🔍 Analyze')

st.markdown("""
<style>
[data-testid = "stFileUploaderDropzone"] {border : 1px solid !important; border-color:green !important; font-weight:bold !important;}
[data-testid="stBaseButton-secondary"]{border:1px solid; background:green; border-color:green; color:white; font-weight:bold; border-radius:12px;}
[data-testid="stFileUploaderDropzone"]{border:2px dashed !important; border-color:green !important; padding:60px !important;}
[data-testid="stFileUploaderDropzoneInstructions"]{}
</style>
""", unsafe_allow_html=True)


if img and status and crop:
    image = Image.open(img)
    image = image.resize((224,224)).convert('RGB')
    img_tensor = transform(image)
    img_tensor = torch.unsqueeze(img_tensor, 0)
    print(img_tensor.shape)
    label_map = torch.load(f"label_map/{crop.lower()}_lab_map.pt")
    nlabels = len(label_map)
    new_model = CNN_ResBlock(nlabels)
    new_model.load_state_dict(torch.load(f"models/{crop.lower()}_model.pt"))
    new_model.eval()
    pred = new_model(img_tensor)
    prob = torch.softmax(pred, dim = 1)[0]
    disease_ind = int(torch.argmax(pred, dim = 1))
    confidence = int(prob[disease_ind]*100)
    print(pred)
    print(prob, confidence)
    print(label_map)
    disease = label_map[disease_ind]

    with open('Disease_cure.csv') as fobj:
        read = csv.DictReader(fobj)

        for i in read:
            if i['crop'].lower() == crop.lower() and i['disease'].lower() == disease.lower():
                data = i

    if data['disease'].lower() == 'healthy':
        st.divider()
        st.write('')
        st.markdown(f"""
        <div style = "text-align : center;
        font-size : 70px;" >
        ✅
        </div>
        <div style = "text-align : center;
        font-weight : bold;
        font-family: Poppins;
        font-size : 30px;
        color : green;">
        Your Crop Is Healthy
        </div>
        <div style = "text-align : center;
        font-family : Poppins;
        font-size : 17px">
        No Disease appear in {crop} leaf <br>
        Your Crop appears to be in good condition
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.write(f"""
        <div style = "text-align : center;
        font-family : Poppins;
        border : 1px solid;
        border-color:green;
        padding :3px;
        background-color:#E6FFE6;
        color : #008000;
        width : 200px;
        margin:auto;
        border-radius:13px;
        ">
        CONFIDENCE - {confidence}
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.write("")
        st.write("")
        st.markdown(f"""
                    <div style = "
                    font-size:18px;
                    font-family : Poppins;
                    padding :30px;
                    background-color:white;
                    border : 2px dashed;
                    border-color : green;
                    width : 900px;
                    margin:auto;
                    border-radius:13px;
                    ">
                    <div style = "letter-spacing:3px; padding:25px; color : green; padding-left:0px; font-size:15px;"> MONITORING TIPS
                    <div style = "font-size:17px; color:black;"> ✨ {data['prevention'].split('|')[0].title()}</div>
                    <hr style="border:0.5px solid #DCE8D1;">
                    <div style = "font-size:17px; color:black;"> ✨ {data['prevention'].split('|')[1].title()}</div>
                    <hr style="border:0.5px solid #DCE8D1;">
                    <div style = "font-size:17px; color:black;"> ✨ {data['prevention'].split('|')[2].title()}</div>
                    </div>
                    </div>""", unsafe_allow_html=True)

    else:
        st.divider()
        st.write('')
        st.markdown(f"""
            <div style = "text-align : center;
            font-size : 70px;" >
            ⚠️
            </div>
            <div style = "text-align : center;
            font-weight : bold;
            font-family: Inter;
            font-size : 30px;
            color : red;">
            {disease}
            </div>
            <div style = "text-align : center;
            font-family : Poppins;
            font-size : 19px">
            Detected in {crop} ⟶ {data['severity']} Severity
            </div>
            """, unsafe_allow_html=True)
        st.write("")
        st.write("")
        colors = {'Red': ['#FFBCBC', '#A60000'], 'Yellow': ['FFF5BA', '#FFD901']}
        st.write(f"""
            <div style = "display:flex;
            justify-content:center;
            gap: 10px;">
            <div style = "text-align : center;
            font-family : Poppins;
            padding :3px;
            background-color:#E6FFE6;
            border : 1px solid;
            border-color : green;
            color : #008000;
            width : 200px;
            border-radius:13px;
            ">
            CONFIDENCE - {confidence}%
            </div>
            <div style = "text-align : center;
            font-family : Poppins;
            border : 1px solid;
            border-color : orange;
            padding : 3px;
            color : brown;
            width : 200px;
            border-radius:13px;
            ">
            🔴 Act within {data['act_within']} 
            </div>
            </div>

            """, unsafe_allow_html=True)
        st.write("")
        st.write("")
        st.markdown(f"""
                <div style = "
                font-size:18px;
                font-family : Poppins;
                padding :30px;
                background-color:white;
                border : 2px dashed;
                border-color : green;
                width : 900px;
                margin:auto;
                border-radius:13px;
                ">
                <div style = "letter-spacing:3px; padding:25px; color : grey; padding-left:0px; font-size:15px;"> TREATMENT PLAN
                <div style="color:black;">🐛 PESTICIDE : <span style = font-size:17px>{data['pesticide']}</span></div>
                <hr style="border:0.5px solid #DCE8D1;">
                <div style="color:black;">⚗️ DOSAGE : <span style = font-size:17px>{data['dosage']}</span></div>
                <hr style="border:0.5px solid #DCE8D1;">
                <div style="color:black;">📅 FREQUENCY : <span style = font-size:17px>{data['frequency']}</span></div>
                <hr style="border:0.5px solid #DCE8D1;">
                <div style="color:black;">🌿 ORGANIC ALTERNATIVE : <span style = font-size:17px>{data['organic_alternative']}</span></div>
                <hr style="border:0.5px solid #DCE8D1;">
                <div style="color:black;">📉 CROP lOSS(UNTREATED) : <span style = "color:#FF5C5C; font-size:17px;">{data['crop_loss_untreated']} Expected Yield</span></div>
                <hr style="border:0.5px solid #DCE8D1;">
                <div style="color:black;">📈 RECOVERY PROBABILITY — <span style = "color:green; font-size:17px"> {data['recovery_probability']} With Proper Treatment</span></div>
                <hr style="border:0.5px solid #DCE8D1;">
                <div style="color:black;">📈 RECOVERY TIME — <span style = font-size:17px>{data['recovery_time']}</span></div>
                </div>
                </div>
                """, unsafe_allow_html=True)
        st.write("")


