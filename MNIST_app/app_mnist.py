import os 
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from streamlit_drawable_canvas import st_canvas
class LeNetClassifier(nn.Module):
    def __init__(self,num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels = 1, out_channels = 6, kernel_size = 5, padding = 'same' )
        self.avgpool1 = nn.AvgPool2d(kernel_size = 2)
        self.conv2 = nn.Conv2d(in_channels = 6, out_channels = 16,kernel_size = 5)
        self.avgpool2 = nn.AvgPool2d(kernel_size = 2)
        self.flatten = nn.Flatten()
        self.fc_1 = nn.Linear(16 * 5 * 5, 120)
        self.fc_2 = nn.Linear(120, 84)
        self.fc_3 = nn.Linear(84, num_classes)
    
    def forward(self, inputs):
        outputs = self.conv1(inputs)
        outputs = self.avgpool1(outputs)
        outputs = F.relu(outputs)
        outputs = self.conv2(outputs)
        outputs = self.avgpool2(outputs)
        outputs = F.relu(outputs)
        outputs = self.flatten(outputs)
        outputs = self.fc_1(outputs)
        outputs = self.fc_2(outputs)
        outputs = self.fc_3(outputs)
        return outputs

@st.cache_resource
def load_model(model_path,num_classes = 10):
    lenet_model = LeNetClassifier(num_classes)
    lenet_model.load_state_dict(torch.load(model_path,weights_only=True, map_location = torch.device('cpu')))
    lenet_model.eval()
    return lenet_model
model = load_model('lenet_model.pt')

def inference(image,model):
    w,h = image.size
    if w!=h:
        crop = transforms.CenterCrop(min(w,h))
        image = crop(image)
        wnew,hnew = image.size
    img_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28,28)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.1307], std=[0.3081])
    ])
    img_new = img_transform(image)
    img_new = img_new.unsqueeze(0)
    with torch.no_grad():
        predictions = model(img_new)
    preds = torch.softmax(predictions,dim=1)
    p_max,yhat = torch.max(preds,1)
    return p_max.item()*100,yhat.item(),preds[0].numpy()
def preprocess_canvas_image(img_gray):
    # 1. Tìm khung chữ nhật bao quanh nét vẽ trắng (bỏ phần nền đen thừa xung quanh)
    bbox = img_gray.getbbox()
    if bbox is None:
        return img_gray

    cropped = img_gray.crop(bbox)

    # 2. Thu phóng chữ số vừa khít vào ô 20x20 (giữ đúng tỷ lệ dài/rộng như chuẩn MNIST)
    w, h = cropped.size
    if w > h:
        new_w = 20
        new_h = max(1, int(round(20 * h / w)))
    else:
        new_h = 20
        new_w = max(1, int(round(20 * w / h)))

    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # 3. Dán chữ số vào chính giữa nền đen 28x28 (tạo viền đệm 4px xung quanh)
    mnist_img = Image.new("L", (28, 28), color=0)
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    mnist_img.paste(resized, (paste_x, paste_y))

    return mnist_img
def main():
    st.title('Digit Recognition')
    st.subheader('Model: LeNet. Dataset: MNIST')
    tab1, tab2 = st.tabs(["Vẽ chữ số", "Tải ảnh lên"])
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            canvas_results = st_canvas(
                fill_color="rgba(255, 165, 0, 0.3)",
                stroke_width=22,
                stroke_color="#FFFFFF",
                background_color='#000000',
                height=280,
                width=280,
                drawing_mode='freedraw',
                return_image_data=True,
                key='canvas',
            )
        if canvas_results.image_data is not None:
            img_array = canvas_results.image_data.astype(np.uint8)
            img = Image.fromarray(img_array).convert("L")

            if np.sum(np.array(img)) > 0:
                processed_img = preprocess_canvas_image(img)
                conf, label, probs = inference(processed_img, model)
                with col2:
                    st.subheader(f"Prediction: **{label}**")
                    st.write(f"Confidence: **{conf:.2f}%**")
                    for digit, prob in enumerate(probs):
                        st.progress(float(prob), text=f"{digit}: {prob * 100:.1f}%")

    with tab2:
        uploaded_file = st.file_uploader("Choose an image (PNG, JPG)", type=['png', 'jpg', 'jpeg'])
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Ảnh đã tải lên", width=250)

            conf, label, probs = inference(image, model)
            with col2:
                st.subheader(f"Prediction: **{label}**")
                st.write(f"Confidence: **{conf:.2f}%**")
                for digit, prob in enumerate(probs):
                    st.progress(float(prob), text=f"{digit}: {prob * 100:.1f}%")
            
if __name__ == "__main__":
    main()