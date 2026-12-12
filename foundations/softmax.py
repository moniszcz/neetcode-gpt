import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        shifted = z - np.max(z)
        exponent = np.exp(shifted)
        exponent = (exponent) / sum(exponent)
        return np.round(exponent, 4)