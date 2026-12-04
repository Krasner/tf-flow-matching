import tensorflow as tf
import tensorflow_probability as tfp
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import os
from tqdm import tqdm

os.makedirs("./figures", exist_ok=True)

# generate data distribution
N = 10000
x_min, x_max = -4, 4
y_min, y_max = -4, 4
resolution = 100

x = np.linspace(x_min, x_max, resolution)
y = np.linspace(y_min, y_max, resolution)
X,Y = np.meshgrid(x,y)

length = 4
checker = np.indices((length, length)).sum(axis=0) % 2

samples = []
while len(samples) < N:
    x_sample = np.random.uniform(x_min, x_max)
    y_sample = np.random.uniform(y_min, y_max)

    i = int((x_sample - x_min) / (x_max - x_min) * length)
    j = int((y_sample - y_min) / (y_max - y_min) * length)

    if checker[j, i] == 1:
        samples.append((x_sample, y_sample))

samples = np.array(samples).reshape((-1, 2)).astype(np.float32)
plt.plot(samples[:, 0], samples[:, 1], '.')
plt.savefig("./figures/data.png")
plt.close()

# simple MLP model that will learn the velocity field
class Block(tf.keras.layers.Layer):
    def __init__(self, channels=512, **kwargs):
        super().__init__(**kwargs)
        self.chan = channels
        self.dense = tf.keras.layers.Dense(channels)
        self.act = tf.keras.layers.ReLU()

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"channels": self.chan})
        return cfg

    def call(self, x, training=True):
        return self.act(self.dense(x, training=training))

class MLP(tf.keras.Model):
    def __init__(self, channels_data=2, channels_t = 512, num_layers=5, hidden=512):
        super().__init__()
        self.chan_d = channels_data
        self.chan_t = channels_t
        self.hidden = hidden
        self.n_layers = num_layers

        self.fc_in = tf.keras.layers.Dense(hidden)
        self.fc_out = tf.keras.layers.Dense(channels_data)

        self.t_scale = 1000.0
        half_dim = self.chan_t // 2
        freqs = tf.exp(-np.log(10000.0) * tf.range(half_dim, dtype=tf.float32) / (half_dim - 1))
        self.freqs = freqs[None, :]     # (1, half_dim)
        
        self.t_in = tf.keras.layers.Dense(hidden) # after converting scalar to positional embedding

        self.blocks = tf.keras.Sequential(
            [Block(hidden) for _ in range(num_layers)]
        )
    # good time conditioning is crucial!
    def _t_embed(self, t):
        t = t * self.t_scale
        emb = t * self.freqs
        emb = tf.concat((tf.sin(emb), tf.cos(emb)), 1)
        return emb

    def call(self, x, training=True):
        d, t = x
        d = self.fc_in(d, training=training)
        t = self.t_in(self._t_embed(t), training=training)

        d = d + t
        y = self.blocks(d, training=training)
        y = self.fc_out(y)
        return y

# training
@tf.function(jit_compile=True)
def train_step(batch):
    bs = tf.shape(batch)[0]
    noise = tf.random.normal(tf.shape(batch)) # gaussian noise (x0)
    t = tf.random.uniform((bs, 1))
    # linear interpolation from noise to data
    x_t = (1.0 - t) * noise + t * batch
    # target = (batch - x_t) / (1.0 - t) # this is the vector from x_t to batch (x1)
    target = batch - noise # same as above but x1 - x0

    with tf.GradientTape() as tape:
        pred = model((x_t, t), training=True) # this is the velocity vector!
        loss = tf.reduce_mean(tf.square(target - pred))

    grads = tape.gradient(loss, model.trainable_weights)
    opt.apply_gradients(zip(grads, model.trainable_weights))
    return loss

batch_size = 1024
max_steps = 10_000

model = MLP()
opt = tf.keras.optimizers.AdamW(learning_rate = 5e-4)
model((tf.zeros((1, 2)), tf.zeros((1, 1))))   # build weights before tf.function

dataset = tf.data.Dataset.from_tensor_slices(samples)
dataset = dataset.shuffle(len(samples), reshuffle_each_iteration=True)
dataset = dataset.batch(batch_size, drop_remainder=True)

step = 0
with tqdm(desc="Steps") as pbar:
    while step < max_steps:
        for batch in dataset:
            _ = train_step(batch)
            step += 1
            pbar.update(1)

# inference
@tf.function
def velocity(t, x): 
    # tfp calls ode_fn(t, state); t is a scalar
    t_batch = tf.fill((tf.shape(x)[0], 1), t)
    return model((x, t_batch), training=False)

xt = tf.random.normal((1000, 2))
history = [xt.numpy()]
steps = 1000
times = np.arange(0.,1.0, 1.0/steps)

solver = tfp.math.ode.DormandPrince(atol=1e-4, rtol=1e-4)
history = solver.solve(
    velocity,
    0.0, # t0
    xt, # initial states
    solution_times=tf.linspace(0.0, 1.0, steps),
)
history = list(history.states.numpy())

plt.plot(history[-1][:, 0], history[-1][:, 1], '.')
plt.savefig("./figures/last_ode.png")
plt.close()


fig, ax = plt.subplots()
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)

# 2. Initialize an empty scatter plot artist
scatter = ax.scatter([], [], c="blue", s=40)

def update(points):
    # points is a 2D array of shape (N, 2)
    scatter.set_offsets(points)
    return (scatter,)

ani = animation.FuncAnimation(
    fig,
    update,
    frames=history,
    interval=10,  # milliseconds between frames
    blit=True
)

# 5. Save as MP4 (requires FFmpeg installed)
ani.save("./figures/points_ode_animation.mp4", writer="ffmpeg", fps=100, dpi=150)
plt.close(fig)