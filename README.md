# CIFAR-10 in 730 bytes

`cifar_730_net_numpy.py` is a complete image classifier, weights included. It gets **54.42%** of the 10,000 CIFAR-10 test images right. Guessing gets 10%.

It is built on [byte-sized-classifiers](https://github.com/elcronos/byte-sized-classifiers) by Camilo Pestana, whose 733-byte net scores 50.80%.

## Check it

```sh
git clone https://github.com/elcronos/byte-sized-classifiers camilo
pip install "numpy>=2" pyarrow pillow
cd camilo
python -m bytesize.evaluate ../cifar_730_net_numpy.py
```

## What changed

1. **Five weights per byte, not four.** Each weight is -1, 0 or +1. Five of them have 243 combinations, which fit in one byte once the file is read as Latin-1.
2. **Mirror averaging.** The program scores each photo and its mirror image and adds the two.
3. **Different layer sizes.** 12, 7 and 8 channels in place of 8, 8 and 8.
4. **Tuning single weights.** After training, one weight at a time is changed and kept if it lowers the loss on training images.

## How it was tested

Designs and weights were chosen on the last 5,000 training images, where this program scores 55.78%. The test images were used once, for the final score of this program.

## Files

`trainer.py` trains, `s1.py` compares designs, `s2.py` trains the two chosen ones, `polish.py` tunes single weights, `render.py` writes the program and `pick.py` scores candidates on held-out images. Training needs PyTorch and a Mac GPU. Results vary a little between runs.

The training recipe and program layout are adapted from byte-sized-classifiers (MIT, see `LICENSE-byte-sized-classifiers`).

## Credits

- **[Camilo Pestana](https://github.com/elcronos/byte-sized-classifiers)** wrote the 733-byte net this one builds on, its training recipe and the scoring script.
- **[Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563)** had the original idea: a 154-byte program that reads handwritten digits.
- **[smol-cifar](https://github.com/arkaung/smol-cifar)** is where Camilo's nets got the short way to unpack base-3 weights, which this program also uses.
