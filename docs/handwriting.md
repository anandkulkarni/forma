# Read a handwritten line with Forma

A handwritten line has letters at irregular positions. We have a picture and the correct text, but nobody has marked where each letter begins. Our network will learn to produce a sequence of characters from that pair. By the end you can call `extractText(figure)` and inspect both the text and a score.

Start in the repository root with [Forma installed](../README.md#run-forma-on-different-machines). Run terminal commands in PowerShell or a shell on macOS or Linux. Paste Forma code into `forma repl`. The [complete scripts](../examples/handwriting/) work together, so you can rerun one stage at a time.

| Goal | Script | What it produces |
| --- | --- | --- |
| Check a derivative | [neuron.forma](../examples/handwriting/neuron.forma) | One loss and two gradients |
| Get the data | [prepare.forma](../examples/handwriting/prepare.forma) | Grayscale line images and four lists of labels |
| Design the model | [Ink.forma](../examples/handwriting/Ink.forma) | Reusable network, loss and reader functions |
| Fit the parameters | [train.forma](../examples/handwriting/train.forma) | `.forma-local/reader-v2.npz` |
| Draw the model | [diagram.forma](../examples/handwriting/diagram.forma) | Editable SVG, vector PDF and a 300 dpi PNG |
| Read the README samples | [gallery.forma](../examples/handwriting/gallery.forma) | Four predictions from the second validation split |
| Read one line | [read.forma](../examples/handwriting/read.forma) | Text and mean peak confidence |
| Check accuracy | [evaluate.forma](../examples/handwriting/evaluate.forma) | Character and word error rates |

**Already have the trained checkpoint?** Skip to [Read your own handwriting](#read-your-own-handwriting). A fresh clone contains the program. The dataset and model stay on the machine that trained it.

## Build one neuron

The input `x` is a number. The neuron multiplies it by a weight `w`, adds a bias `b` and passes the result through the rectified linear unit, `relu`. ReLU keeps positive values and maps everything else to zero.

Try `forma run examples/handwriting/neuron.forma`. This example uses only the core installation.

```forma
neuron(x, w, b) := relu(w * x + b)
w := tracked(2)
b := tracked(-1)
prediction := neuron(3, w, b)
loss := (prediction - 4)^2
print(primal(loss), backward(loss, w), backward(loss, b))
```

The answer is approximately `1, 6, 2`. Here is how to check it on paper.

1. **Forward pass.** Compute `3*2 - 1 = 5`. The target is 4. The squared difference is 1.
2. **Backward pass.** Differentiating the square gives `2*(5-4) = 2`. ReLU is on its positive branch, so its slope is 1. The slope of `w*3 + b` with respect to `w` is 3. The gradient is therefore `2*1*3 = 6`. The bias gradient is `2*1*1 = 2`.
3. **Update.** With learning rate `1/20`, subtract `6/20` from the weight and `2/20` from the bias. The new prediction is `3*1.7 - 1.1 = 4`. A single step lands on the target in this deliberately simple example.

To perform the update in code, try this in a fresh session.

```forma
neuron(x, w, b) := relu(w*x + b)
step(w, b) := do {
    u := tracked(w)
    v := tracked(b)
    loss := (neuron(3,u,v) - 4)^2
    [w - backward(loss,u)/20, b - backward(loss,v)/20]
}
print(step(2, -1))
```

The idea comes from Andrej Karpathy’s [micrograd](https://github.com/karpathy/micrograd). `tracked` creates a leaf in a calculation graph. Each operation records its parents. `primal` reads the computed number. `backward` starts with a gradient of one at the loss, visits the graph in reverse order, and adds the contributions of all paths to each leaf. Both uses of `u` matter in `u*u`.

**Try it.** Change the bias to `-7` in the first example. The neuron is now inactive. Its output is 0, its loss is 16, and both gradients vanish. This shows one reason the choice of initial weights matters.

## Download and unpack IAM

Install the optional runtime in the same virtual environment as the CLI.

```sh
python -m pip install -e ".[handwriting]"
forma run examples/handwriting/prepare.forma
```

The second command runs the following Forma program.

```forma
counts := prepareIAM(".forma-local/iam")
print(counts.train, counts.validation, counts.validation2, counts.test)
```

Expect `6161 900 940 1861` after the progress messages. [U.-V. Marti and H. Bunke’s IAM Handwriting Database 3.0](https://zenodo.org/records/19003721) is the original University of Bern collection, now hosted on Zenodo with the authors’ permission. The release lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Review those terms before reuse. The [original IAM download page](https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database) describes the dataset layout.

The loader needs about 691 MB of downloads. Allow about 1.5 GB of local space for the archives, selected PNGs and checkpoint, plus space for Python packages. It requests only three files over HTTPS.

| Archive | How the program uses it |
| --- | --- |
| `ascii.tar` | Read `lines.txt`, pair each line ID with its transcription and turn the word separator `\|` into a space. Preserve case, punctuation and the spacing around punctuation. |
| `largeWriterIndependentTextLineRecognitionTask.zip` | Read the four official lists of line IDs. Check that every ID occurs once and has a label. |
| `lines.tar` | Stream through the images and write only the selected PNGs under `.forma-local/iam/lines/`. |

The [loader](../forma/iam.py) checks each file’s size and SHA-256 digest. Running it again reuses valid archives. If a digest fails, move the named archive aside and rerun preparation. A verified archive downloaded manually from the same release can go into the same folder. No login or access token goes into a script.

Open `.forma-local/iam/train.tsv` locally. Each row has an ID, a tab and the expected text. The corresponding image is `lines/<ID>.png`. The files keep different writers in separate splits. Use `train` to update weights and `validation` to select the best epoch. We reserve `validation2` for experiments and examples and `test` for final measurement.

## Turn pixels into neurons

Open [Ink.forma](../examples/handwriting/Ink.forma). The current reader is `deep`. The smaller `network` function remains available for the original checkpoint. The image loader turns a tightly cropped line into ink intensity, with zero for paper. It resizes the writing to 44 pixels high, caps its width at 1,280 pixels and adds a small margin. The resulting tensor has dimensions `[batch, 1, 48, width]`. A tensor here is a rectangular array of numbers. The second dimension counts color channels.

One neuron saw one number. A convolutional neuron looks at a small rectangle, multiplies each input by a learned weight and adds the products. A 3 by 3 patch with one channel uses nine weights. Sliding the same nine weights across the image lets the same neuron find a stroke anywhere. Each output channel gets its own filter.

```forma
features(x, key, inputs, outputs) := do {
    filters := weight(key, [outputs, inputs, 3, 3])
    relu(batchNorm(conv2d(x, filters)))
}
```

`weight` declares trainable numbers. Its name identifies the parameter group. The default He initialization scales the random values according to the number of inputs. `batchNorm` normalizes the channels and saves running statistics for prediction. `maxPool` keeps the strongest response in each window.

Follow a batch through the network. Here `W` is the padded width. The network tracks each line’s actual frame count separately.

| After | Channels | Height | Width |
| --- | ---: | ---: | ---: |
| Grayscale input | 1 | 48 | W |
| Edges and a 2 by 2 pool | 32 | 24 | W/2 |
| Curves and a 2 by 2 pool | 64 | 12 | W/4 |
| Stroke features and a 2 by 1 pool | 96 | 6 | W/4 |
| Letter features and a 2 by 1 pool | 160 | 3 | W/4 |
| Line features and a 3 by 1 pool | 192 | 1 | W/4 |

Why stop shrinking the width? Each remaining column becomes a time step. We need enough steps for letters, spaces and gaps between repeated letters.

Before the height reaches one, three `refine` blocks each combine two 3 by 3 convolutions with an identity shortcut. The result is `relu(x + change)`. The direct path preserves a fine stroke even when a later convolution picks up a different feature.

The `context` function now repeats six times. A 1 by 5 filter with a dilation of 8 samples five positions spread over 33 columns. Dilations of 1, 2, 4, 8, 2 and 1 let the network borrow information from surrounding letters and then revisit local details. `dropout` randomly removes some responses during training. It switches off at inference.

The last convolution assigns a score to each character and an extra blank symbol. A bias shifts each class score. `toSequence` rearranges the result into `[time, batch, classes]`. These raw scores are called logits.

### Draw the model before training

Run `forma run examples/handwriting/diagram.forma`. Follow the [diagram tutorial](network-diagrams.md) to trace your own function. For this figure, an example width of 768 pixels yields 192 time positions, each with 80 scores.

[![The deeper handwriting network, from a single-channel image to 192 rows of class logits](graphs/reader-architecture.png)](graphs/reader-architecture.svg)

## Choose a loss for unaligned text

Suppose the target is **book**. Let `_` denote the extra blank. The frame sequence `b b _ o o _ o k k` first collapses adjacent repeats to `b _ o _ o k`. Removing blanks then gives `book`. Without the blank separating the two runs of `o`, they would merge. The blank is also different from a printed space, which is an ordinary character.

Many frame sequences spell the same line. **Connectionist temporal classification (CTC)** adds their probabilities and takes the negative logarithm. A dynamic program does the sum without enumerating every path. The training objective averages the losses of the lines in a batch.

```forma
objective(logits, targets) := ctcLoss(logits, targets)
```

The network and objective are ordinary pure Forma functions. The trainer builds their computation graph once and replays it on new images. The [reverse pass](../forma/tape.py) follows the same rules you used for one neuron. For tensors, [the kernels](../forma/tensors.py) use PyTorch for operations including convolution and CTC and their local derivatives. Forma controls the graph traversal, gradient accumulation and Adam updates. Training calls neither PyTorch autograd nor an external OCR service.

## Train with minibatches and Adam

The [training script](../examples/handwriting/train.forma) supplies the network and the loss as arguments.

```forma
import Ink as ink

best := trainCTC(ink.deep, ink.objective, ".forma-local/iam", ".forma-local/reader-v2.npz",
    epochs: 72, batch: 24, rate: 0.001, seed: 42, augment: "elastic", ema: 0.99)
print("Best epoch", best.epoch, "validation CER", best.cer, "saved to", best.path)
```

Before a full run you can check the installation cheaply. Start `forma repl -I examples/handwriting` in the repository root, then enter the following lines. This example uses a separate checkpoint, so it leaves a trained reader intact.

```forma
import Ink as ink
trial := trainCTC(ink.deep, ink.objective, ".forma-local/iam", ".forma-local/trial.npz",
    epochs: 1, batch: 2, limit: 8, device: "cpu", augment: "elastic", ema: 0.99)
print(trial.path)
```

Eight lines are enough to test the pipeline. To learn to read, exit the REPL with `:quit` and run the full script in the terminal.

```sh
forma run examples/handwriting/train.forma
```

1. Shuffle lines of similar widths and group them into batches of 24. Padding to a common width now wastes fewer pixels. With `augment: "elastic"`, the trainer varies width, slant and stroke thickness and smoothly displaces nearby pixels to simulate changes in the baseline and letter spacing. It recomputes the valid CTC length after stretching each line. Validation and test images receive no random changes.
2. Run the forward pass. Measure CTC loss against the correct text. Backpropagate to get a gradient `g` for each weight.
3. Ordinary minibatch stochastic gradient descent would update `w` to `w - rate*g`. Adam keeps a running mean `m` of the gradients and a running mean `v` of their squares. It corrects both for their initial zeros and divides each step by an estimate of the gradient scale.
4. Keep a second copy of the model for evaluation. After the first update, each new weight in this copy is `0.99*previousAverage + 0.01*currentWeight`. This exponential moving average (EMA) also smooths batch normalization statistics. Adam continues to update the original weights. Use `ema: 0` to turn averaging off.
5. After one full pass through the training set, called an epoch, switch off dropout and measure validation error on the averaged model with one view. Replace the checkpoint only when the validation character error rate improves.

For update number `t` starting at 1, the [Adam implementation](../forma/tensors.py) computes the following element by element. The right side of each line uses the values available at that step.

```text
m     = 0.9*m   + 0.1*g
v     = 0.999*v + 0.001*g*g
mHat  = m/(1 - 0.9^t)
vHat  = v/(1 - 0.999^t)
wNext = w - rate*mHat/(sqrt(vHat) + 1e-8)
```

The learning rate warms up over the first 100 updates or the whole run if shorter. A cosine schedule gradually brings it toward a tenth of the requested rate. The full network has 2,310,512 trainable numbers. Each epoch contains 257 updates, including a smaller final batch.

The default `device: "auto"` selects CUDA when available and falls back to CPU. A supported NVIDIA GPU speeds up a full run. Follow the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for a build matching your system. Use `device: "cuda"` to require CUDA. Lower `batch` if memory is tight. The seed makes comparisons easier, though different devices can produce different results.

The checkpoint stores weights, normalization statistics, the alphabet and the network description. Training starts from scratch on each call. Give a new experiment another filename to preserve your current model. You can interrupt after a saved epoch and still use that checkpoint for inference. Loading requires the same network definition. For the original reader, keep `loadCTC(ink.network, ".forma-local/reader.npz")`. For the new reader, use `ink.deep` and `reader-v2.npz`. You can keep both checkpoints side by side.

## Read your own handwriting

Use a photo or scan of one horizontal line of English handwriting. Crop out other lines, page borders and large margins. Keep the dots above letters and tails below the baseline. A clear dark pen on white paper works well. The model has a fixed English alphabet with digits, spaces and selected punctuation. It has no page layout analysis, dictionary or spell checker.

Run the [demo](../examples/handwriting/read.forma) against one line from the second validation split.

```sh
forma run examples/handwriting/read.forma
```

For your own image, start a REPL from the repository root. The `-I` option tells Forma where to find `Ink.forma`.

```sh
forma repl -I examples/handwriting
```

Load the weights once. Change the filename on the `readImage` line to a PNG or JPEG on your machine.

```forma
import Ink as ink
reader := loadCTC(ink.deep, ".forma-local/reader-v2.npz")
extractText(figure) := ink.readText(reader, figure)
picture := readImage("docs/graphs/iam/e06-041-04.png")
answer := extractText(picture)
print(answer.text)
print(answer.confidence)
```

`readImage` creates a Forma `Figure`. Use `show(picture)` to check the crop. If you already have a figure, pass it directly to `extractText`. The reader can rasterize a plot, but the model learned from handwriting and axes or labels can confuse it. Inference stays on the local machine.

`ink.readText` uses `decodeCTC(reader, picture, views: 3)`. It averages the class probabilities from the original line and two copies shifted in opposite directions by one row and 1.5 columns. Adjacent frames can disagree about the center of a letter. To compensate for the resulting broader peaks, the decoder multiplies the blank score by `exp(-0.6)` before choosing each label. These settings were compared on validation data. Use `decodeCTC(reader, picture)` for a single forward pass without the blank adjustment.

For each character run, `confidence` uses the largest probability assigned to the emitted character. The combined score averages those peaks. An empty result receives 0. It ignores characters the model missed entirely. **A high score does not guarantee a correct line.** Try `forma run examples/handwriting/gallery.forma` and compare the four predictions to the [README images](../README.md#handwriting-examples). In the fourth example the model reads “absolute” as “absolule”.

## Measure the errors

Once you’ve selected your model, evaluate it on writers held out from training.

```sh
forma run examples/handwriting/evaluate.forma
```

Character error rate (CER) counts insertions, deletions and substitutions needed to turn the reference into the prediction, divided by the total number of reference characters. For example, `book` becoming `bok` costs one deletion, giving a CER of 25%. Word error rate (WER) uses whitespace-separated words. In this example the entire word is wrong, so WER is 100%. Both metrics pool edits and reference lengths across the split. Punctuation, case and IAM’s spacing affect the scores.

The 72-epoch CUDA run with seed 42 selected epoch 72 using the lowest single-view validation CER (7.37%, with 26.21% WER). Three-view decoding on the same validation set gave 6.71% CER and 24.51% WER. The table compares the original checkpoint and the new one on the same 1,861 held-out test lines.

| Reader | Parameters | Character errors / 81,676 | Word errors / 17,616 | Entire lines correct |
| --- | ---: | ---: | ---: | ---: |
| Original, one view | 1,720,688 | 9,051 (11.08%) | 6,020 (34.17%) | 160 |
| Deeper model, one view | 2,310,512 | 7,032 (8.61%) | 4,789 (27.19%) | 249 |
| Deeper model, three views | 2,310,512 | 6,613 (8.10%) | 4,549 (25.82%) | 296 |

The new model and training recipe account for 2,019 fewer character edits. Three-view decoding saves another 419 edits at the cost of two extra forward passes. To reproduce the single-view result, change `views: 3` to `views: 1` in [evaluate.forma](../examples/handwriting/evaluate.forma). These measurements describe individual runs. Changing the seed, hardware or library versions can change the scores.

Use the prediction as a first transcription and review it. For a next experiment, train a second model with a different dropout rate, save it separately and compare the validation scores. Leave the test set aside while choosing settings.
