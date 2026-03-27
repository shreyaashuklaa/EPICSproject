import tensorflow as tf
import os, shutil

h5_path = "models/best_efficientnetb0.h5"
out_dir = "models/saved_model_effnet"

# remove old folder if exists
if os.path.exists(out_dir):
    shutil.rmtree(out_dir)

print("Loading H5 model...")
model = tf.keras.models.load_model(h5_path, compile=False)
print("H5 model loaded.")

print("Saving as SavedModel...")
tf.keras.models.save_model(model, out_dir, save_format="tf")
print("SavedModel created at:", out_dir)
