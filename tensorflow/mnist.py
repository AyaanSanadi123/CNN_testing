import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load and Preprocess the Dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Reshape to add the channel dimension: (Batch, Height, Width, Channels)
# TensorFlow defaults to NHWC (channels-last) format
x_train = x_train.reshape((-1, 28, 28, 1)).astype("float32") / 255.0
x_test = x_test.reshape((-1, 28, 28, 1)).astype("float32") / 255.0

# Create tf.data.Dataset pipelines for efficient batching and shuffling
BATCH_SIZE = 64
train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(10000).batch(BATCH_SIZE)
test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(BATCH_SIZE)

# 2. Define the CNN Architecture (Subclassing API)
class MNISTConvNet(models.Model):
    def __init__(self):
        super().__init__()
        # Block 1: 28x28x1 -> 14x14x32
        self.conv1 = layers.Conv2D(filters=32, kernel_size=3, padding="same", activation="relu")
        self.pool1 = layers.MaxPooling2D(pool_size=(2, 2))
        
        # Block 2: 14x14x32 -> 7x7x64
        self.conv2 = layers.Conv2D(filters=64, kernel_size=3, padding="same", activation="relu")
        self.pool2 = layers.MaxPooling2D(pool_size=(2, 2))
        
        # Classification Head
        self.flatten = layers.Flatten()
        self.fc1 = layers.Dense(128, activation="relu")
        self.dropout = layers.Dropout(0.25)
        # Output raw logits (no softmax here for better numerical stability)
        self.fc2 = layers.Dense(10)

    def call(self, x, training=False):
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.flatten(x)
        x = self.fc1(x)
        if training:
            x = self.dropout(x, training=training)
        return self.fc2(x)

model = MNISTConvNet()

# 3. Compile the Model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    # from_logits=True applies softmax internally inside the loss function
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"]
)

# 4. Train and Evaluate
print("Starting training...")
model.fit(train_ds, epochs=5, validation_data=test_ds)

test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"\nFinal Test Accuracy: {test_acc * 100:.2f}%")