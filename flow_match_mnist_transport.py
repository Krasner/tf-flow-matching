import tensorflow as tf
import tensorflow_datasets as tfds

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import os
from tqdm import tqdm

"""
Learning to transition between classes
"""

os.makedirs("./figures", exist_ok=True)

(ds_train, ds_test), ds_info = tfds.load(
    'mnist',
    split=['train', 'test'],
    shuffle_files=True,
    as_supervised=True,
    with_info=True,
)

# UNet that learns the velocity field: 28x28 -> 14x14 -> 7x7, so every output pixel sees the whole digit
layers = tf.keras.layers
NUM_CLASSES = 10


def sinusoidal_embedding(t, dim, scale=1000.0, max_period=10000.0):
    """t: (B, 1) in [0, 1] -> (B, dim)"""
    half = dim // 2
    freqs = tf.exp(-np.log(max_period) * tf.range(half, dtype=tf.float32) / (half - 1))
    args = (t * scale) * freqs[None, :]
    return tf.concat([tf.sin(args), tf.cos(args)], axis=-1)


def _groups(ch):
    return 32 if ch % 32 == 0 else 8


class ResBlock(layers.Layer):
    """GroupNorm-SiLU-Conv x2, conditioned on (time + class) embedding via scale/shift."""

    def __init__(self, in_ch, out_ch, dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        self.norm1 = layers.GroupNormalization(_groups(in_ch), epsilon=1e-5)
        self.conv1 = layers.Conv2D(out_ch, 3, padding="same")
        self.emb_proj = layers.Dense(2 * out_ch, kernel_initializer="zeros")
        self.norm2 = layers.GroupNormalization(_groups(out_ch), epsilon=1e-5)
        self.drop = layers.Dropout(dropout)
        self.conv2 = layers.Conv2D(out_ch, 3, padding="same", kernel_initializer="zeros")
        self.skip = layers.Conv2D(out_ch, 1) if in_ch != out_ch else layers.Identity()

    def call(self, x, emb, training=False):
        h = self.conv1(tf.nn.silu(self.norm1(x)))
        scale, shift = tf.split(self.emb_proj(emb)[:, None, None, :], 2, axis=-1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(self.drop(tf.nn.silu(h), training=training))
        return self.skip(x) + h


class AttentionBlock(layers.Layer):
    """Self-attention over all H*W positions."""

    def __init__(self, channels, heads=4, **kwargs):
        super().__init__(**kwargs)
        self.norm = layers.GroupNormalization(_groups(channels), epsilon=1e-5)
        self.mha = layers.MultiHeadAttention(heads, channels // heads)
        self.proj = layers.Dense(channels, kernel_initializer="zeros")

    def call(self, x):
        b = tf.shape(x)[0]
        _, h, w, c = x.shape
        t = tf.reshape(self.norm(x), (b, h * w, c))
        t = self.proj(self.mha(t, t))
        return x + tf.reshape(t, (b, h, w, c))


class UNet(tf.keras.Model):
    def __init__(self, channels_data=1, base=64, mults=(1, 2, 2), num_res=2, attn_levels=(2,),
                 emb_dim=256, num_classes=NUM_CLASSES, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.num_levels = len(mults)
        self.num_res = num_res
        self.t_dim = base

        # time: sinusoid -> MLP; class: learned table (labels are categories, not numbers)
        self.t_mlp1 = layers.Dense(emb_dim, activation="silu")
        self.t_mlp2 = layers.Dense(emb_dim)
        self.class_emb = layers.Embedding(num_classes, emb_dim)

        self.stem = layers.Conv2D(base, 3, padding="same")

        ch = base
        skip_chs = [ch]
        self.down_res, self.down_attn, self.downsamples = [], [], []
        for lvl, m in enumerate(mults):
            out = base * m
            for _ in range(num_res):
                self.down_res.append(ResBlock(ch, out, dropout))
                self.down_attn.append(AttentionBlock(out) if lvl in attn_levels else layers.Identity())
                ch = out
                skip_chs.append(ch)
            if lvl != self.num_levels - 1:
                self.downsamples.append(layers.Conv2D(ch, 3, strides=2, padding="same"))
                skip_chs.append(ch)

        self.mid_res1 = ResBlock(ch, ch, dropout)
        self.mid_attn = AttentionBlock(ch)
        self.mid_res2 = ResBlock(ch, ch, dropout)

        self.up_res, self.up_attn, self.upsamples = [], [], []
        for lvl, m in reversed(list(enumerate(mults))):
            out = base * m
            for _ in range(num_res + 1):
                self.up_res.append(ResBlock(ch + skip_chs.pop(), out, dropout))
                self.up_attn.append(AttentionBlock(out) if lvl in attn_levels else layers.Identity())
                ch = out
            if lvl != 0:
                self.upsamples.append(tf.keras.Sequential([
                    layers.UpSampling2D(2, interpolation="bilinear"),
                    layers.Conv2D(ch, 3, padding="same")]))

        self.out_norm = layers.GroupNormalization(_groups(ch), epsilon=1e-5)
        self.out_conv = layers.Conv2D(channels_data, 3, padding="same", kernel_initializer="zeros")

    def call(self, inputs, training=False):
        x, t, label = inputs
        emb = self.t_mlp2(self.t_mlp1(sinusoidal_embedding(t, self.t_dim)))
        emb = tf.nn.silu(emb + self.class_emb(tf.reshape(label, (-1,))))

        h = self.stem(x)
        hs = [h]
        i = 0
        for lvl in range(self.num_levels):
            for _ in range(self.num_res):
                h = self.down_attn[i](self.down_res[i](h, emb, training=training))
                hs.append(h)
                i += 1
            if lvl != self.num_levels - 1:
                h = self.downsamples[lvl](h)
                hs.append(h)

        h = self.mid_res1(h, emb, training=training)
        h = self.mid_attn(h)
        h = self.mid_res2(h, emb, training=training)

        i = 0
        for k in range(self.num_levels):
            for _ in range(self.num_res + 1):
                h = tf.concat([h, hs.pop()], axis=-1)
                h = self.up_attn[i](self.up_res[i](h, emb, training=training))
                i += 1
            if k != self.num_levels - 1:
                h = self.upsamples[k](h)

        return self.out_conv(tf.nn.silu(self.out_norm(h)))

# training
@tf.function(jit_compile=True)
def train_step(batch0, batch1, label):
    bs = tf.shape(batch0)[0]
    # noise = tf.random.normal(tf.shape(batch)) # gaussian noise (x0)
    t = tf.random.uniform((bs, 1))
    _t = tf.reshape(t, (bs, 1, 1, 1))
    # linear interpolation from noise to data
    # x_t = (1.0 - _t) * batch0 + _t * batch1
    sigma = tf.random.uniform((bs, 1, 1, 1), 0.0, 0.1)
    x0 = batch0 + sigma * tf.random.normal(tf.shape(batch0))
    x_t = (1.0 - _t) * x0 + _t * batch1

    # target = batch1 - batch0 # same as above but x1 - x0
    target = batch1 - x0

    with tf.GradientTape() as tape:
        pred = model((x_t, t, label), training=True) # this is the velocity vector!
        loss = tf.reduce_mean(tf.square(target - pred))

    grads = tape.gradient(loss, model.trainable_weights)
    opt.apply_gradients(zip(grads, model.trainable_weights))
    return loss

batch_size = 256
max_steps = 10_000

model = UNet()
lr = tf.keras.optimizers.schedules.CosineDecay(5e-4, max_steps)
opt = tf.keras.optimizers.AdamW(learning_rate=lr, use_ema=True, ema_momentum=0.999)

model((tf.zeros((1,28,28,1)), tf.zeros((1, 1)), tf.zeros((1,), tf.int32)))   # build weights before tf.function

# need to create per-class datasets
# will return tuples of (classN, classN+1)
def filter_by_label(target_lbl):
    def predicate(x, y):
        return tf.equal(y, target_lbl)
    return predicate

dataset = ds_train.shuffle(ds_info.splits['train'].num_examples, reshuffle_each_iteration=True)
dataset = [dataset.filter(filter_by_label(lbl)).prefetch(tf.data.AUTOTUNE) for lbl in range(10)]
dataset = [tf.data.Dataset.zip(d0, d1).prefetch(tf.data.AUTOTUNE) for d0, d1 in zip(dataset[:-1], dataset[1:])]
dataset = tf.data.Dataset.sample_from_datasets(dataset, stop_on_empty_dataset=True, rerandomize_each_iteration=True)
dataset = dataset.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

ds_val = ds_test.filter(filter_by_label(0)).shuffle(10000).batch(1)

step = 0
with tqdm(desc="Steps") as pbar:
    while step < max_steps:
        for batch in dataset:
            image0 = tf.cast(batch[0][0], tf.float32) / 255.0
            image1 = tf.cast(batch[1][0], tf.float32) / 255.0

            label0 = tf.cast(batch[0][1], tf.int32)
            _ = train_step(image0, image1, label0)
            step += 1
            pbar.update(1)

# inference
@tf.function(jit_compile=True)
def infer(x, t, lbl):
    return model((x, t, lbl), training=False)

# Using CC flow matching to smoothly transfer between classes
xt = tf.cast(next(iter(ds_val.take(1)))[0], tf.float32) / 255.0
history = [xt.numpy()]
last = [xt.numpy()]
steps = 500
times = np.arange(0.,1.0, 1.0/steps)

for label in range(9):
    labels = tf.fill((1,), tf.constant(label, tf.int32)) # source class of this hop

    for i, t in tqdm(enumerate(times)):
        t_batch = tf.fill((1, 1), tf.constant(t, tf.float32))
        dxdt = infer(xt, t_batch, labels)
        xt = xt + dxdt * 1.0/steps
        history.append(xt.numpy())

    last.append(xt.numpy())
    xt = tf.clip_by_value(xt, 0.0, 1.0)

fig, ax = plt.subplots(3, 4, figsize=(16,16))
for i in range(10):
    ax[divmod(i, 4)].imshow(last[i][0,...,0])
plt.savefig("./figures/mnist_cc_transition.png")
plt.close(fig)

fig, ax = plt.subplots(1, 1, figsize=(8,8))
handle = ax.imshow(np.zeros((28,28)),vmin=-1.0, vmax=1.0)
ax.axis("off")

def update(frame):
    handle.set_data(frame[0, ..., 0])
    return (handle, )

ani = animation.FuncAnimation(
    fig,
    update,
    frames=history,
    interval=10,  # milliseconds between frames
    blit=True
)

# 5. Save as MP4 (requires FFmpeg installed)
ani.save("./figures/mnist_cc_transition.mp4", writer="ffmpeg", fps=100, dpi=150)
plt.close(fig)