# Representation "BBSDh" (black box shift detection, hard): the frozen
# model's predicted class.
#
# Source: Rabanser, Guennemann & Lipton (2019), "Failing Loudly", NeurIPS
# (BBSD itself goes back to Lipton, Wang & Smola 2018).
# Code: https://github.com/steverab/failing-loudly, commit 42afd11,
# shift_reductor.py L92-96 (reduce, BBSDh branch).
#
# Changes from the original, all marked "CHANGED" below:
#   - plain function instead of the ShiftReductor class;
#   - the prediction itself (`pred = model.predict(X)`) is done by
#     01_information_source/model_predictions.py, so this function starts from
#     the predicted probabilities; the image reshape of X is dropped;
#   - the model is our frozen gradient-boosting classifier instead of
#     Rabanser's ResNet.
#
# Input: output of model_predictions.get_model_predictions, shape (n, 2).
# Output: predicted class per row (0 = no sepsis, 1 = sepsis), shape (n,).
# For two classes, argmax equals a 0.5 threshold on P(sepsis) - the same
# rule as the stored y_pred column.
#
# The output is discrete. Rabanser test it with a chi-squared test
# (shift_tester.py, test_chi2_shift), not with KS.
#
# Original license:
#
# MIT License
#
# Copyright (c) 2019 Stephan Rabanser
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import numpy as np


def bbsdh(pred):  # CHANGED: function; pred = model predictions (n, n_classes)
    # shift_reductor.py L95 (L93-94, reshape of X and model.predict, done elsewhere)
    pred = np.argmax(pred, axis=1)
    return pred
