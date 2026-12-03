import tensorflow as tf
import tensorflow_datasets as tfds

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import os
from tqdm import tqdm

"""
Learning to transition between classes, with classifier guidance at inference.
"""

os.makedirs("./figures", exist_ok=True)
tf.keras.utils.set_random_seed(0)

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

# ---------------------------------------------------------------------------
# classifiers
#   guide: steers the flow at inference. SiLU + average pooling and noise augmentation
#          give it smooth, informative input gradients.
#   judge: independent classifier used only for evaluation, so guidance can't "win" by
#          producing adversarial pixels that only fool the guide.
# ---------------------------------------------------------------------------
def make_guide_classifier(width=32):
    return tf.keras.Sequential([
        layers.Input((28, 28, 1)),
        layers.Conv2D(width, 3, padding="same", activation="silu"),
        layers.Conv2D(width, 3, padding="same", activation="silu"),
        layers.AveragePooling2D(2),
        layers.Conv2D(2 * width, 3, padding="same", activation="silu"),
        layers.Conv2D(2 * width, 3, padding="same", activation="silu"),
        layers.AveragePooling2D(2),
        layers.Flatten(),
        layers.Dense(128, activation="silu"),
        layers.Dense(NUM_CLASSES),
    ], name="guide_classifier")


def make_judge_classifier(width=64):
    return tf.keras.Sequential([
        layers.Input((28, 28, 1)),
        layers.Conv2D(width, 5, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(width, 5, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(256, activation="relu"),
        layers.Dense(NUM_CLASSES),
    ], name="judge_classifier")


def classifier_dataset(noise_max):
    def prep(x, y):
        x = tf.cast(x, tf.float32) / 255.0
        if noise_max > 0:
            x = x + tf.random.uniform((), 0.0, noise_max) * tf.random.normal(tf.shape(x))
        return x, y
    return (ds_train.shuffle(60000).map(prep, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(256).prefetch(tf.data.AUTOTUNE))


def train_classifier(clf, noise_max, epochs):
    clf.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                metrics=["accuracy"])
    clf.fit(classifier_dataset(noise_max), epochs=epochs, verbose=2)
    test = ds_test.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)).batch(1000)
    _, acc = clf.evaluate(test, verbose=0)
    print(f"{clf.name}: clean test accuracy {acc:.4f}")
    return clf


classifier_epochs = 3
guide_cls = train_classifier(make_guide_classifier(), noise_max=0.3, epochs=classifier_epochs)
judge_cls = train_classifier(make_judge_classifier(), noise_max=0.0, epochs=classifier_epochs)


# ---------------------------------------------------------------------------
# flow model training (same as flow_match_mnist_transport.py)
# ---------------------------------------------------------------------------
@tf.function(jit_compile=True)
def train_step(batch0, batch1, label):
    bs = tf.shape(batch0)[0]
    t = tf.random.uniform((bs, 1))
    _t = tf.reshape(t, (bs, 1, 1, 1))
    # corrupt the source slightly so each hop learns to clean up imperfect inputs
    sigma = tf.random.uniform((bs, 1, 1, 1), 0.0, 0.1)
    x0 = batch0 + sigma * tf.random.normal(tf.shape(batch0))
    x_t = (1.0 - _t) * x0 + _t * batch1
    target = batch1 - x0

    with tf.GradientTape() as tape:
        pred = model((x_t, t, label), training=True)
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

# per-class datasets zipped into (classN, classN+1) pairs
def filter_by_label(target_lbl):
    def predicate(x, y):
        return tf.equal(y, target_lbl)
    return predicate

dataset = ds_train.shuffle(ds_info.splits['train'].num_examples, reshuffle_each_iteration=True)
dataset = [dataset.filter(filter_by_label(lbl)).prefetch(tf.data.AUTOTUNE) for lbl in range(10)]
dataset = [tf.data.Dataset.zip(d0, d1).prefetch(tf.data.AUTOTUNE) for d0, d1 in zip(dataset[:-1], dataset[1:])]
dataset = tf.data.Dataset.sample_from_datasets(dataset, stop_on_empty_dataset=True, rerandomize_each_iteration=True)
dataset = dataset.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

step = 0
with tqdm(desc="Steps", total=max_steps) as pbar:
    while step < max_steps:
        for batch in dataset:
            image0 = tf.cast(batch[0][0], tf.float32) / 255.0
            image1 = tf.cast(batch[1][0], tf.float32) / 255.0
            label0 = tf.cast(batch[0][1], tf.int32)
            _ = train_step(image0, image1, label0)
            step += 1
            pbar.update(1)
            if step >= max_steps:
                break

# use the EMA (averaged) weights for inference
opt.finalize_variable_values(model.trainable_variables)


# ---------------------------------------------------------------------------
# classifier-guided inference
# ---------------------------------------------------------------------------
@tf.function(jit_compile=True)
def guided_velocity(x, t, src, w):
    """Flow velocity for hop src -> src+1, nudged toward the guide classifier's class src+1.

    The classifier is applied to the predicted endpoint of the hop, x1_hat = x + (1-t) v,
    which looks like a finished digit even when x_t is a blend of two digits. The gradient is
    taken w.r.t. x1_hat (treating d x1_hat / d x ~ I, i.e. no backprop through the UNet).
    """
    v = model((x, t, src), training=False)
    x1_hat = x + tf.reshape(1.0 - t, (-1, 1, 1, 1)) * v
    with tf.GradientTape() as tape:
        tape.watch(x1_hat)
        logp = tf.nn.log_softmax(guide_cls(x1_hat, training=False))
        logp_target = tf.reduce_sum(tf.gather(logp, src + 1, batch_dims=1))
    g = w * tape.gradient(logp_target, x1_hat)

    # cap per-sample guidance so it never exceeds the flow's own speed
    g_norm = tf.norm(tf.reshape(g, (tf.shape(g)[0], -1)), axis=1)
    v_norm = tf.norm(tf.reshape(v, (tf.shape(v)[0], -1)), axis=1)
    g = g * tf.reshape(tf.minimum(1.0, v_norm / (g_norm + 1e-8)), (-1, 1, 1, 1))
    return v + g


def run_chain(x0, w, ode_steps=500, track=None):
    """Transport x0 (class 0) through 0->1->...->9. Returns [x0, after hop 1, ..., after hop 9]."""
    n = x0.shape[0]
    xt = tf.convert_to_tensor(x0)
    outs = [xt.numpy()]
    w = tf.constant(w, tf.float32)
    dt = 1.0 / ode_steps
    for label in range(9):
        src = tf.fill((n,), tf.constant(label, tf.int32))
        for t in np.linspace(0.0, 1.0, ode_steps, endpoint=False):
            t_batch = tf.fill((n, 1), tf.constant(t, tf.float32))
            xt = xt + guided_velocity(xt, t_batch, src, w) * dt
            if track is not None:
                track.append(xt[0].numpy())
        xt = tf.clip_by_value(xt, 0.0, 1.0)
        outs.append(xt.numpy())
    return outs


def per_hop_accuracy(clf, outs):
    accs = []
    for hop in range(1, 10):
        pred = np.argmax(clf.predict(outs[hop], batch_size=256, verbose=0), axis=-1)
        accs.append(np.mean(pred == hop))
    return np.array(accs)


# fixed evaluation set: the first N_EVAL zeros of the test split
N_EVAL = 256
N_SHOW = 8
test_x, test_y = next(iter(tfds.as_numpy(ds_test.batch(10_000))))
x0_eval = test_x[test_y == 0][:N_EVAL].astype(np.float32) / 255.0

guidance_scales = [0.0, 0.5, 1.0, 2.0, 4.0]
GUIDANCE_SCALE = 1.0     # scale used for the animation

print("\nper-hop accuracy (fraction of samples classified as the intended digit)")
print("hop:              " + " ".join(f"{h:>5d}" for h in range(1, 10)) + "   mean")
history = []
for w in guidance_scales:
    outs = run_chain(x0_eval, w, track=history if w == GUIDANCE_SCALE else None)
    judge_acc = per_hop_accuracy(judge_cls, outs)
    guide_acc = per_hop_accuracy(guide_cls, outs)
    print(f"w={w:<4} judge:     " + " ".join(f"{a:5.2f}" for a in judge_acc) + f"  {judge_acc.mean():5.2f}")
    print(f"w={w:<4} guide:     " + " ".join(f"{a:5.2f}" for a in guide_acc) + f"  {guide_acc.mean():5.2f}")

    # rows = samples, columns = digit 0..9
    fig, ax = plt.subplots(N_SHOW, 10, figsize=(10, N_SHOW))
    for r in range(N_SHOW):
        for c in range(10):
            ax[r, c].imshow(outs[c][r, ..., 0], cmap="gray", vmin=0.0, vmax=1.0)
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(str(c))
    fig.suptitle(f"classifier guidance w={w}, judge mean acc {judge_acc.mean():.2f}")
    plt.tight_layout()
    plt.savefig(f"./figures/mnist_cls_transition_w{w}.png")
    plt.close(fig)

# animation of the first sample at GUIDANCE_SCALE
fig, ax = plt.subplots(1, 1, figsize=(8, 8))
handle = ax.imshow(np.zeros((28, 28)), cmap="gray", vmin=0.0, vmax=1.0)
ax.axis("off")

def update(frame):
    handle.set_data(frame[..., 0])
    return (handle,)

ani = animation.FuncAnimation(fig, update, frames=history, interval=10, blit=True)
ani.save("./figures/mnist_cls_transition.mp4", writer="ffmpeg", fps=100, dpi=150)
plt.close(fig)
