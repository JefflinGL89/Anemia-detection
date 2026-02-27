import tensorflow as tf
print("--- Checking System ---")
print("TensorFlow Version:", tf.__version__)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("SUCCESS! Found GPU:", gpus[0])
else:
    print("Still searching for GPU...")