import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
import numpy as np
import random
import os
import tkinter as tk
from tkinter import messagebox
import matplotlib.pyplot as plt

data_file = "astra_data.csv"
scenario_file = "astra_scenarios.txt"

if not os.path.exists(data_file):
    df = pd.DataFrame({
        "science_feature": [1,2,3,4,5],
        "art_feature": [5,4,3,2,1],
        "experience_feature": [2,3,4,5,6],
        "target": [2,4,6,8,10]
    })
    df.to_csv(data_file, index=False)
else:
    df = pd.read_csv(data_file)

X = df[["science_feature", "art_feature", "experience_feature"]].values
y = df["target"].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = SGDRegressor(max_iter=1000, tol=1e-3)
model.fit(X_scaled, y)

base_scenarios = [
    "This input can open new research pathways.",
    "An idea inspiring future technology design.",
    "A combination of science, art, and experience for novel discoveries.",
    "A creative solution for complex problems.",
    "An opportunity for interdisciplinary collaboration."
]

def best_scenario(scenarios):
    return max(scenarios, key=lambda s: len(s))

def plot_data():
    df_plot = pd.read_csv(data_file)
    Xp = df_plot[["science_feature","art_feature","experience_feature"]].values
    yp = df_plot["target"].values
    preds = model.predict(scaler.transform(Xp))
    plt.figure(figsize=(6,4))
    plt.plot(yp, label="Actual", marker='o')
    plt.plot(preds, label="ASTRA FLUX Prediction", marker='x')
    plt.title("ASTRA FLUX Learning Trend")
    plt.xlabel("Samples")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.show()

def predict_and_learn():
    try:
        nums = [float(entry_science.get()), float(entry_art.get()), float(entry_experience.get())]
        pred = model.predict(scaler.transform([nums]))[0]
        scenarios = random.sample(base_scenarios, 3)
        new_scenario = f"New path: With input {nums}, ASTRA FLUX suggests exploring a creative route."
        scenarios.append(new_scenario)
        best = best_scenario(scenarios)
        with open(scenario_file, "a", encoding="utf-8") as f:
            f.write(f"\nInput: {nums}\n")
            for s in scenarios:
                f.write(f"- {s}\n")
            f.write(f"⭐ Best: {best}\n")
        output_text = f"🔮 Predicted value: {pred:.2f}\n\n✨ Creative scenarios:\n"
        for s in scenarios:
            output_text += f" - {s}\n"
        output_text += f"\n⭐ Best scenario: {best}\n"
        text_output.config(state=tk.NORMAL)
        text_output.delete(1.0, tk.END)
        text_output.insert(tk.END, output_text)
        text_output.config(state=tk.DISABLED)
        new_target = float(entry_target.get())
        df.loc[len(df)] = [nums[0], nums[1], nums[2], new_target]
        df.to_csv(data_file, index=False)
        X = df[["science_feature", "art_feature", "experience_feature"]].values
        y = df["target"].values
        X_scaled = scaler.fit_transform(X)
        model.partial_fit(X_scaled, y)
        messagebox.showinfo("ASTRA FLUX", "✅ ASTRA FLUX learned from new data!")
    except Exception as e:
        messagebox.showerror("Error", f"Input error: {e}")

root = tk.Tk()
root.title("ASTRA FLUX 🌌")
root.geometry("650x500")

tk.Label(root, text="ASTRA FLUX – Final Version").pack(pady=10)

frame_inputs = tk.Frame(root)
frame_inputs.pack(pady=5)

tk.Label(frame_inputs, text="Science:").grid(row=0, column=0)
entry_science = tk.Entry(frame_inputs)
entry_science.grid(row=0, column=1)

tk.Label(frame_inputs, text="Art:").grid(row=1, column=0)
entry_art = tk.Entry(frame_inputs)
entry_art.grid(row=1, column=1)

tk.Label(frame_inputs, text="Experience:").grid(row=2, column=0)
entry_experience = tk.Entry(frame_inputs)
entry_experience.grid(row=2, column=1)

tk.Label(frame_inputs, text="Real Target:").grid(row=3, column=0)
entry_target = tk.Entry(frame_inputs)
entry_target.grid(row=3, column=1)

btn_predict = tk.Button(root, text="Predict + Scenario + Learn", command=predict_and_learn)
btn_predict.pack(pady=10)

btn_plot = tk.Button(root, text="📊 Show Learning Trend", command=plot_data)
btn_plot.pack(pady=5)

text_output = tk.Text(root, height=15, width=80, state=tk.DISABLED)
text_output.pack(pady=10)

root.mainloop()