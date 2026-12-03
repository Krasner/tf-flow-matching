import tensorflow as tf
import tensorflow_datasets as tfds

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import os
from tqdm import tqdm

os.makedirs("./figures", exist_ok=True)

(ds_train, ds_test), ds_info = tfds.load(
    'mnist',
    split=['train', 'test'],
    shuffle_files=True,
    as_supervised=True,
    with_info=True,
)

# simple MLP model that will learn the velocity field
class Block(tf.keras.layers.Layer):
    def __init__(self, channels=512, **kwargs):
        super().__init__(**kwargs)
        self.chan = channels
        self.dense = tf.keras.layers.Conv2D(channels, (3,3), padding="SAME")
        self.act = tf.keras.layers.ReLU()

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"channels": self.chan})
        return cfg

    def call(self, x, training=True):
        return self.act(self.dense(x, training=training))

class MLP(tf.keras.Model):
    def __init__(self, channels_data=1, channels_t=128, num_layers=5, hidden=128):
        super().__init__()
        self.chan_d = channels_data
        self.chan_t = channels_t
        self.hidden = hidden
        self.n_layers = num_layers

        self.fc_in = tf.keras.layers.Conv2D(hidden, (1, 1))
        self.fc_out = tf.keras.layers.Conv2D(channels_data, (1, 1))

        self.t_scale = 1000.0
        self.c_scale = 100.0
        half_dim = self.chan_t // 2
        freqs = tf.exp(-np.log(10000.0) * tf.range(half_dim, dtype=tf.float32) / (half_dim - 1))
        self.freqs = freqs[None, :]     # (1, half_dim)
        
        self.t_in = tf.keras.layers.Dense(hidden * 28 * 28) # after converting scalar to positional embedding
        self.c_in = tf.keras.layers.Dense(hidden * 28 * 28) # after converting scalar to positional embedding

        self.blocks = tf.keras.Sequential(
            [Block(hidden) for _ in range(num_layers)]
        )
    # good time conditioning is crucial!
    def _t_embed(self, t):
        t = t * self.t_scale
        emb = t * self.freqs
        emb = tf.concat((tf.sin(emb), tf.cos(emb)), 1)
        return emb

    def _c_embed(self, c):
        c = c * self.c_scale
        emb = c * self.freqs
        emb = tf.concat((tf.sin(emb), tf.cos(emb)), 1)
        return emb

    def call(self, x, training=True):
        d, t, c  = x
        d = self.fc_in(d, training=training)
        t = self.t_in(self._t_embed(t), training=training)
        t = tf.reshape(t, (-1, 28, 28, self.hidden))

        c = self.c_in(self._c_embed(c), training=training)
        c = tf.reshape(c, (-1, 28, 28, self.hidden))

        d = d + t + c
        y = self.blocks(d, training=training)
        y = self.fc_out(y)
        return y

# training
@tf.function(jit_compile=True)
def train_step(batch, label):
    bs = tf.shape(batch)[0]
    noise = tf.random.normal(tf.shape(batch)) # gaussian noise (x0)
    t = tf.random.uniform((bs, 1))
    _t = tf.reshape(t, (bs, 1, 1, 1))
    # linear interpolation from noise to data
    x_t = (1.0 - _t) * noise + _t * batch
    # target = (batch - x_t) / (1.0 - t) # this is the vector from x_t to batch (x1)
    target = batch - noise # same as above but x1 - x0

    with tf.GradientTape() as tape:
        pred = model((x_t, t, label), training=True) # this is the velocity vector!
        loss = tf.reduce_mean(tf.square(target - pred))

    grads = tape.gradient(loss, model.trainable_weights)
    opt.apply_gradients(zip(grads, model.trainable_weights))
    return loss

batch_size = 256
max_steps = 10_000

model = MLP()
opt = tf.keras.optimizers.AdamW(learning_rate = 5e-4)
model((tf.zeros((1,28,28,1)), tf.zeros((1, 1)), tf.zeros((1, 1))))   # build weights before tf.function

dataset = ds_train.shuffle(ds_info.splits['train'].num_examples, reshuffle_each_iteration=True)
dataset = dataset.batch(batch_size, drop_remainder=True)

step = 0
with tqdm(desc="Steps") as pbar:
    while step < max_steps:
        for batch in dataset:
            images = tf.cast(batch[0], tf.float32) / 255.0
            label = tf.reshape(tf.cast(batch[1], tf.float32), (-1, 1))
            _ = train_step(images, label)
            step += 1
            pbar.update(1)

# inference
xt = tf.random.normal((16, 28, 28, 1))
labels = tf.math.floor(tf.random.uniform((16, 1)) * 10.0)
history = [xt.numpy()]
steps = 500
times = np.arange(0.,1.0, 1.0/steps)
for i, t in tqdm(enumerate(times)):
    t_batch = tf.fill((16, 1), tf.constant(t, tf.float32))
    dxdt = model((xt, t_batch, labels), training=False)
    xt = xt + dxdt * 1.0/steps
    history.append(xt.numpy())

fig, ax = plt.subplots(4, 4, figsize=(16,16))
for i in range(16):
    ax[divmod(i, 4)].imshow(history[-1][i,...,0])
plt.savefig("./figures/mnist_cc_last.png")
plt.close(fig)

fig, ax = plt.subplots(4, 4, figsize=(16,16))

handles = []
for i in range(16):
    a = ax[divmod(i, 4)]
    handles.append(a.imshow(np.zeros((28,28)),vmin=-1.0, vmax=1.0))
    a.axis("off")

def update(frame):
    # frame has shape (16, 28, 28, 1): one image per subplot
    for i in range(16):
        handles[i].set_data(frame[i, ..., 0])
    return handles

ani = animation.FuncAnimation(
    fig,
    update,
    frames=history,
    interval=10,  # milliseconds between frames
    blit=True
)

# 5. Save as MP4 (requires FFmpeg installed)
ani.save("./figures/mnist_cc_animation.mp4", writer="ffmpeg", fps=100, dpi=150)
plt.close(fig)