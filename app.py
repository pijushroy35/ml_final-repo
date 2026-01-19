import pickle
import pandas as pd
import numpy as np
import gradio as gr

import os
import pickle

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "lgr_model.pkl")

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)


mapping = {
    0: "Low Cost",
    1: "Medium Cost",
    2: "High Cost",
    3: "Very High Cost"
}

def predict_price(
    battery_power, blue, clock_speed, dual_sim, fc, four_g,
    int_memory, m_dep, mobile_wt, n_cores, pc,
    px_height, px_width, ram, sc_h, sc_w,
    talk_time, three_g, touch_screen, wifi
):
    def to_int(val):
        return 1 if val == "Yes" else 0

    input_df = pd.DataFrame([[
        battery_power, to_int(blue), clock_speed, to_int(dual_sim), fc, to_int(four_g),
        int_memory, m_dep, mobile_wt, n_cores, pc,
        px_height, px_width, ram, sc_h, sc_w,
        talk_time, to_int(three_g), to_int(touch_screen), to_int(wifi)
    ]], columns=[
        'battery_power', 'blue', 'clock_speed', 'dual_sim', 'fc', 'four_g',
        'int_memory', 'm_dep', 'mobile_wt', 'n_cores', 'pc',
        'px_height', 'px_width', 'ram', 'sc_h', 'sc_w',
        'talk_time', 'three_g', 'touch_screen', 'wifi'
    ])

    prediction = model.predict(input_df)[0]
    prediction = int(np.clip(prediction, 0, 3))
    
    return f"Predicted Price Range: {mapping[prediction]}"

inputs = [
    gr.Slider(500, 2000, step=10, label="Battery Power (mAh)"),
    gr.Radio(["Yes", "No"], label="Has Bluetooth?"),
    gr.Slider(0.5, 3.0, step=0.1, label="Clock Speed"),
    gr.Radio(["Yes", "No"], label="Dual SIM?"),
    gr.Slider(0, 20, step=1, label="Front Camera (MP)"),
    gr.Radio(["Yes", "No"], label="4G Support?"),
    gr.Slider(2, 64, step=1, label="Internal Memory (GB)"),
    gr.Slider(0.1, 1.0, step=0.1, label="Mobile Depth (cm)"),
    gr.Slider(80, 200, step=1, label="Mobile Weight (g)"),
    gr.Slider(1, 8, step=1, label="CPU Cores"),
    gr.Slider(0, 20, step=1, label="Primary Camera (MP)"),
    gr.Slider(0, 1960, step=10, label="Pixel Height"),
    gr.Slider(500, 1998, step=10, label="Pixel Width"),
    gr.Slider(256, 3998, step=1, label="RAM (MB)"),
    gr.Slider(5, 19, step=1, label="Screen Height (cm)"),
    gr.Slider(0, 18, step=1, label="Screen Width (cm)"),
    gr.Slider(2, 20, step=1, label="Talk Time (hours)"),
    gr.Radio(["Yes", "No"], label="3G Support?"),
    gr.Radio(["Yes", "No"], label="Touch Screen?"),
    gr.Radio(["Yes", "No"], label="WiFi?")
]

app = gr.Interface(
    fn=predict_price,
    inputs=inputs,
    outputs='text',
    title="Mobile Price Predictor"
)

app.launch(share=True)
