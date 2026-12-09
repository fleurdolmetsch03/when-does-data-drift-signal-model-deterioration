# Representation "BBSDs" (black box shift detection, soft): the frozen
# model's full predicted probability vector.
#
# Source: Rabanser, Guennemann & Lipton (2019), "Failing Loudly", NeurIPS
# (BBSD itself goes back to Lipton, Wang & Smola 2018).
# Code: https://github.com/steverab/failing-loudly, commit 42afd11,
# shift_reductor.py L85-89 (reduce, BBSDs branch).
#
# Changes from the original, all marked "CHANGED" below:
#   - plain function instead of the ShiftReductor class;
#   - the prediction itself (`pred = model.predict(X)`) is done by
#     01_information_source/model_predictions.py, so this function starts from
#     the predicted probabilities; the image reshape of X is dropped;
#   - the model is our frozen gradient-boosting classifier (predict_proba)
#     instead of Rabanser's ResNet softmax. BBSD only needs a classifier's
#     outputs, so the method is unchanged in kind;
#   - only the P(sepsis) column is kept.
#     The original keeps all class columns; with two classes the second
#     column is exactly 1 - the first, so KS gives identical results for
#     both and the Bonferroni rule would double the p-value for no reason.
#
# Input: output of model_predictions.get_model_predictions, shape (n, 2):
# column 0 = P(no sepsis), column 1 = P(sepsis).
# Output: P(sepsis), shape (n, 1).
#
# Also serves as the representation "Prediction Vector" from the taxonomy:
# for the binary sepsis model both are the same thing.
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


def bbsds(pred):  # CHANGED: function; pred = model predictions (n, n_classes)
    # shift_reductor.py L88 (L86-87, reshape of X and model.predict, done elsewhere)
    pred = pred.reshape((len(pred), np.prod(pred.shape[1:])))
    pred = pred[:, [1]]  # CHANGED: keep only P(sepsis) (binary case)
    return pred
