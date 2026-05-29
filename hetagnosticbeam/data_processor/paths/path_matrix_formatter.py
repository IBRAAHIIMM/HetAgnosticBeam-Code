import numpy as np


class PathMatrixFormatter:
    """A class for transforming path matrices using different decomposition methods."""

    def __init__(self, method="rank-1"):
        """
        Initialize the formatter with a specific decomposition method.

        Args:
            method (str): Decomposition method to use ("rank-1" or "cholesky")
        """
        self.method = method

    @staticmethod
    def is_hermitian(matrix, tol=1e-15):
        """Check if a matrix is Hermitian."""
        return np.allclose(matrix, matrix.conj().T, atol=tol)

    @staticmethod
    def is_PD(matrix):
        """Check if a matrix is positive definite."""
        return np.all(np.linalg.eigvalsh(matrix) >= 0)

    def check_hermitian(self, Rs):
        """
        Check if all path matrices for all users are Hermitian.

        Args:
            Rs: numpy array of shape (num_users, L, d, d) containing path matrices

        Returns:
            bool: True if all matrices are Hermitian, False otherwise
        """
        num_users, L, d, d = Rs.shape
        hermitians = []
        for ue in range(num_users):
            hermitians.append([self.is_hermitian(Rs[ue][ell]) for ell in range(L)])

        if (np.sum(np.array(hermitians)) == num_users * L):
            print(f"All path matrices are Hermitian")
        else:
            print(f"Some path matrices are not Hermitian")
            print(f"Number of non-Hermitian path matrices: {num_users * L - np.sum(np.array(hermitians))}")
            print(f"Number of Hermitian path matrices: {np.sum(np.array(hermitians))}")

    def decompose(self, Rs):
        """
        Decompose path matrices using the specified method.

        Args:
            Rs: numpy array of shape (num_users, L, d, d) containing path matrices

        Returns:
            Transformed matrices according to the decomposition method
        """
        num_users, L, d, d = Rs.shape

        if self.method == "rank-1":
            return np.array([self._decompose_rank_1(Rs[n]) for n in range(num_users)])
        elif self.method == "cholesky":
            return self._decompose_cholesky(Rs)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def recompose(self, Rs_transformed):
        """
        Recompose path matrices using the specified method.

        Args:
            Rs_transformed: Transformed matrices from decompose()

        Returns:
            Reconstructed path matrices
        """
        num_users = Rs_transformed.shape[0]

        if self.method == "rank-1":
            return np.array([self._recompose_rank_1(Rs_transformed[n]) for n in range(num_users)])
        elif self.method == "cholesky":
            return self._recompose_cholesky(Rs_transformed)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _decompose_rank_1(self, Rs):
        """Decompose a single user's path matrices using rank-1 decomposition."""
        L, d, d = Rs.shape

        eigvals, eigvectors = np.linalg.eigh(Rs)
        ind_maxeig = np.argmax(eigvals, axis=1)
        maxeigs = np.max(eigvals, axis=1)

        max_eigvectors = eigvectors[np.arange(L), :, ind_maxeig]
        max_eigvectors *= np.sqrt(np.expand_dims(maxeigs, axis=1))
        return max_eigvectors

    def _recompose_rank_1(self, Q):
        """Recompose a single user's transformed matrices using rank-1 method."""
        L, d = Q.shape
        Q = np.expand_dims(Q, axis=2)
        return Q @ np.transpose(Q.conj(), [0, 2, 1])

    def _cholesky_to_vector(self, L_matrix):
        """Convert Cholesky matrices to flattened vectors."""
        N, L, d, _ = L_matrix.shape
        tril_indices = np.tril_indices(d)
        return L_matrix[:, :, tril_indices[0], tril_indices[1]]

    def _vector_to_cholesky(self, vec):
        """Convert flattened vectors back to Cholesky matrices."""
        N, L, tril_len = vec.shape
        d = int((np.sqrt(8 * tril_len + 1) - 1) / 2)
        L_matrix = np.zeros((N, L, d, d), dtype=vec.dtype)
        tril_indices = np.tril_indices(d)
        L_matrix[:, :, tril_indices[0], tril_indices[1]] = vec
        return L_matrix

    def _decompose_cholesky(self, Rs):
        """Decompose path matrices using Cholesky decomposition."""
        L_matrix = np.linalg.cholesky(Rs + np.eye(4)[np.newaxis, np.newaxis, ...] * 1e-15)
        return self._cholesky_to_vector(L_matrix)

    def _recompose_cholesky(self, L_flatten):
        """Recompose path matrices from Cholesky decomposition."""
        L_matrix = self._vector_to_cholesky(L_flatten)
        return np.matmul(L_matrix, np.transpose(L_matrix.conj(), [0, 1, 3, 2]))