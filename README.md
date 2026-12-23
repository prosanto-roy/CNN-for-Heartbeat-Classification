ECG Heartbeat Classification using 1D CNN

A deep learning project that classifies single-lead ECG heartbeats into 5 categories using a regularized 1D Convolutional Neural Network (CNN) built with TensorFlow/Keras on the MIT-BIH Arrhythmia dataset.

Dataset

The model is trained and evaluated on the MIT-BIH Arrhythmia Dataset (shayanfazeli/heartbeat on Kaggle):

Training set (mitbih_train.csv): 87,554 heartbeats

Test set (mitbih_test.csv): 21,892 heartbeats

Input shape: 187 time steps per beat ((187, 1))

Missing values: 0

Preprocessing & Imbalance Handling

Split the training data into stratified train/validation sets (90% train / 10% validation) using train_test_split(..., stratify=y_train, random_state=42).

Reshaped inputs to (samples, 187, 1) for 1D convolution.

Addressed severe class imbalance using dampened class weights (np.sqrt of compute_class_weight('balanced', ...) passed as a Python dict), which stabilized validation loss and improved minority-class precision compared to raw balanced weights.

Model Architecture

A 1D CNN designed for time-series ECG signals:

Input(shape=(187, 1))

Conv1D(32, 5, activation="relu") → BatchNormalization() → MaxPooling1D(2)

Conv1D(67, 5, activation="relu") → BatchNormalization() → MaxPooling1D(2)

Conv1D(128, 3, padding="same", activation="relu") → GlobalAveragePooling1D() → Dropout(0.3)

Dense(64, activation="relu") → Dense(5, activation="softmax")
Optimizer: Adam (learning_rate=1e-3)
Loss: sparse_categorical_crossentropy
Batch size: 128
Epochs: 10
Accuracy : 0.96
