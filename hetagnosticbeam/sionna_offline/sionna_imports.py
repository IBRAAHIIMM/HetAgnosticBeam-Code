import tensorflow as tf
import numpy as np

PI = 3.141592653589793
SPEED_OF_LIGHT = 299792458
H = 6.62607015 * 10 ** (-34)
DIELECTRIC_PERMITTIVITY_VACUUM = 8.8541878128e-12 # F/m
ALPHA_MAX = 32 # Maximum value
BOLTZMANN_CONSTANT = 1.380649e-23  # J / K


############# ANTENNA PATTERNS #############

def polarization_model_1(c_theta, theta, phi, slant_angle):
    # pylint: disable=line-too-long
    r"""Model-1 for polarized antennas from 3GPP TR 38.901

    Transforms a vertically polarized antenna pattern :math:`\tilde{C}_\theta(\theta, \varphi)`
    into a linearly polarized pattern whose direction
    is specified by a slant angle :math:`\zeta`. For example,
    :math:`\zeta=0` and :math:`\zeta=\pi/2` correspond
    to vertical and horizontal polarization, respectively,
    and :math:`\zeta=\pm \pi/4` to a pair of cross polarized
    antenna elements.

    The transformed antenna pattern is given by (7.3-3) [TR38901]_:


    .. math::
        \begin{align}
            \begin{bmatrix}
                C_\theta(\theta, \varphi) \\
                C_\varphi(\theta, \varphi)
            \end{bmatrix} &= \begin{bmatrix}
             \cos(\psi) \\
             \sin(\psi)
            \end{bmatrix} \tilde{C}_\theta(\theta, \varphi)\\
            \cos(\psi) &= \frac{\cos(\zeta)\sin(\theta)+\sin(\zeta)\sin(\varphi)\cos(\theta)}{\sqrt{1-\left(\cos(\zeta)\cos(\theta)-\sin(\zeta)\sin(\varphi)\sin(\theta)\right)^2}} \\
            \sin(\psi) &= \frac{\sin(\zeta)\cos(\varphi)}{\sqrt{1-\left(\cos(\zeta)\cos(\theta)-\sin(\zeta)\sin(\varphi)\sin(\theta)\right)^2}}
        \end{align}


    Input
    -----
    c_tilde_theta: array_like, complex
        Zenith pattern

    theta: array_like, float
        Zenith angles wrapped within [0,pi] [rad]

    phi: array_like, float
        Azimuth angles wrapped within [-pi, pi) [rad]

    slant_angle: float
        Slant angle of the linear polarization [rad].
        A slant angle of zero means vertical polarization.

    Output
    ------
    c_theta: array_like, complex
        Zenith pattern

    c_phi: array_like, complex
        Azimuth pattern
    """
    if slant_angle == 0:
        return c_theta, tf.zeros_like(c_theta)
    if slant_angle == PI / 2:
        return tf.zeros_like(c_theta), c_theta
    sin_slant = tf.cast(tf.sin(slant_angle), theta.dtype)
    cos_slant = tf.cast(tf.cos(slant_angle), theta.dtype)
    sin_theta = tf.sin(theta)
    cos_theta = tf.cos(theta)
    sin_phi = tf.sin(phi)
    cos_phi = tf.cos(phi)
    sin_psi = sin_slant * cos_phi
    cos_psi = cos_slant * sin_theta + sin_slant * sin_phi * cos_theta
    norm = tf.sqrt(1 - (cos_slant * cos_theta - sin_slant * sin_phi * sin_theta) ** 2)
    sin_psi = tf.math.divide_no_nan(sin_psi, norm)
    cos_psi = tf.math.divide_no_nan(cos_psi, norm)
    c_theta = c_theta * tf.complex(cos_psi, tf.zeros_like(cos_psi))
    c_phi = c_theta * tf.complex(sin_psi, tf.zeros_like(sin_psi))
    return c_theta, c_phi


def polarization_model_2(c, slant_angle):
    # pylint: disable=line-too-long
    r"""Model-2 for polarized antennas from 3GPP TR 38.901

    Transforms a vertically polarized antenna pattern :math:`\tilde{C}_\theta(\theta, \varphi)`
    into a linearly polarized pattern whose direction
    is specified by a slant angle :math:`\zeta`. For example,
    :math:`\zeta=0` and :math:`\zeta=\pi/2` correspond
    to vertical and horizontal polarization, respectively,
    and :math:`\zeta=\pm \pi/4` to a pair of cross polarized
    antenna elements.

    The transformed antenna pattern is given by (7.3-4/5) [TR38901]_:

    .. math::
        \begin{align}
            \begin{bmatrix}
                C_\theta(\theta, \varphi) \\
                C_\varphi(\theta, \varphi)
            \end{bmatrix} &= \begin{bmatrix}
             \cos(\zeta) \\
             \sin(\zeta)
            \end{bmatrix} \tilde{C}_\theta(\theta, \varphi)
        \end{align}

    Input
    -----
    c_tilde_theta: array_like, complex
        Zenith pattern

    slant_angle: float
        Slant angle of the linear polarization [rad].
        A slant angle of zero means vertical polarization.

    Output
    ------
    c_theta: array_like, complex
        Zenith pattern

    c_phi: array_like, complex
        Azimuth pattern
    """
    cos_slant_angle = tf.cos(slant_angle)
    c_theta = c * tf.complex(cos_slant_angle, tf.zeros_like(cos_slant_angle))
    sin_slant_angle = tf.sin(slant_angle)
    c_phi = c * tf.complex(sin_slant_angle, tf.zeros_like(sin_slant_angle))
    return c_theta, c_phi


def iso_pattern(theta, phi, slant_angle=0.0,
                polarization_model=2, dtype=tf.complex64):
    r"""
    Isotropic antenna pattern with linear polarizarion

    Input
    -----
    theta: array_like, float
        Zenith angles wrapped within [0,pi] [rad]

    phi: array_like, float
        Azimuth angles wrapped within [-pi, pi) [rad]

    slant_angle: float
        Slant angle of the linear polarization [rad].
        A slant angle of zero means vertical polarization.

    polarization_model: int, one of [1,2]
        Polarization model to be used. Options `1` and `2`
        refer to :func:`~sionna.rt.antenna.polarization_model_1`
        and :func:`~sionna.rt.antenna.polarization_model_2`,
        respectively.
        Defaults to `2`.

    dtype : tf.complex64 or tf.complex128
        Datatype.
        Defaults to `tf.complex64`.

    Output
    ------
    c_theta: array_like, complex
        Zenith pattern

    c_phi: array_like, complex
        Azimuth pattern


    .. figure:: ../figures/iso_pattern.png
        :align: center
    """
    rdtype = dtype.real_dtype
    theta = tf.cast(theta, rdtype)
    phi = tf.cast(phi, rdtype)
    slant_angle = tf.cast(slant_angle, rdtype)
    if not theta.shape == phi.shape:
        raise ValueError("theta and phi must have the same shape.")
    if polarization_model not in [1, 2]:
        raise ValueError("polarization_model must be 1 or 2")
    c = tf.ones_like(theta, dtype=dtype)
    if polarization_model == 1:
        return polarization_model_1(c, theta, phi, slant_angle)
    else:
        return polarization_model_2(c, slant_angle)


def dipole_pattern(theta, phi, slant_angle=0.0,
                   polarization_model=2, dtype=tf.complex64):
    r"""
    Short dipole pattern with linear polarizarion (Eq. 4-26a) [Balanis97]_

    Input
    -----
    theta: array_like, float
        Zenith angles wrapped within [0,pi] [rad]

    phi: array_like, float
        Azimuth angles wrapped within [-pi, pi) [rad]

    slant_angle: float
        Slant angle of the linear polarization [rad].
        A slant angle of zero means vertical polarization.

    polarization_model: int, one of [1,2]
        Polarization model to be used. Options `1` and `2`
        refer to :func:`~sionna.rt.antenna.polarization_model_1`
        and :func:`~sionna.rt.antenna.polarization_model_2`,
        respectively.
        Defaults to `2`.

    dtype : tf.complex64 or tf.complex128
        Datatype.
        Defaults to `tf.complex64`.

    Output
    ------
    c_theta: array_like, complex
        Zenith pattern

    c_phi: array_like, complex
        Azimuth pattern


    .. figure:: ../figures/dipole_pattern.png
        :align: center
    """
    rdtype = dtype.real_dtype
    k = tf.cast(tf.sqrt(1.5), dtype)
    theta = tf.cast(theta, rdtype)
    phi = tf.cast(phi, rdtype)
    slant_angle = tf.cast(slant_angle, rdtype)
    if not theta.shape == phi.shape:
        raise ValueError("theta and phi must have the same shape.")
    if polarization_model not in [1, 2]:
        raise ValueError("polarization_model must be 1 or 2")
    c = k * tf.complex(tf.sin(theta), tf.zeros_like(theta))
    if polarization_model == 1:
        return polarization_model_1(c, theta, phi, slant_angle)
    else:
        return polarization_model_2(c, slant_angle)


def directional_dipole_pattern(theta, phi, slant_angle=0.0,
                               polarization_model=2, dtype=tf.complex64):
    r"""
    Directional short dipole pattern with linear polarization that is zero
    when phi not in [-pi/2, pi/2] (front hemisphere only)

    This pattern is based on the standard dipole pattern but with a directional
    mask that zeros out the back hemisphere (phi outside [-pi/2, pi/2]).

    Input
    -----
    theta: array_like, float
        Zenith angles wrapped within [0,pi] [rad]

    phi: array_like, float
        Azimuth angles wrapped within [-pi, pi) [rad]

    slant_angle: float
        Slant angle of the linear polarization [rad].
        A slant angle of zero means vertical polarization.

    polarization_model: int, one of [1,2]
        Polarization model to be used. Options `1` and `2`
        refer to :func:`~sionna.rt.antenna.polarization_model_1`
        and :func:`~sionna.rt.antenna.polarization_model_2`,
        respectively.
        Defaults to `2`.

    dtype : tf.complex64 or tf.complex128
        Datatype.
        Defaults to `tf.complex64`.

    Output
    ------
    c_theta: array_like, complex
        Zenith pattern (zero in back hemisphere)

    c_phi: array_like, complex
        Azimuth pattern (zero in back hemisphere)
    """
    rdtype = dtype.real_dtype
    k = tf.cast(tf.sqrt(1.5), dtype)
    theta = tf.cast(theta, rdtype)
    phi = tf.cast(phi, rdtype)
    slant_angle = tf.cast(slant_angle, rdtype)

    if not theta.shape == phi.shape:
        raise ValueError("theta and phi must have the same shape.")
    if polarization_model not in [1, 2]:
        raise ValueError("polarization_model must be 1 or 2")

    # Wrap phi to [-PI, PI] range to handle any input range
    phi_wrapped = tf.math.floormod(phi + PI, 2 * PI) - PI

    # Create directional mask: 1 for front hemisphere [-pi/2, pi/2], 0 for back
    mask = tf.cast(
        tf.logical_and(phi_wrapped >= -PI / 2, phi_wrapped <= PI / 2),
        rdtype
    )

    # Start with standard dipole pattern and apply directional mask
    c_base = k * tf.sin(theta) * mask  # Apply mask to the magnitude
    c = tf.complex(c_base, tf.zeros_like(c_base))

    if polarization_model == 1:
        return polarization_model_1(c, theta, phi_wrapped, slant_angle)
    else:
        return polarization_model_2(c, slant_angle)

def hw_dipole_pattern(theta, phi, slant_angle=0.0,
                      polarization_model=2, dtype=tf.complex64):
    # pylint: disable=line-too-long
    r"""
    Half-wavelength dipole pattern with linear polarizarion (Eq. 4-84) [Balanis97]_

    Input
    -----
    theta: array_like, float
        Zenith angles wrapped within [0,pi] [rad]

    phi: array_like, float
        Azimuth angles wrapped within [-pi, pi) [rad]

    slant_angle: float
        Slant angle of the linear polarization [rad].
        A slant angle of zero means vertical polarization.

    polarization_model: int, one of [1,2]
        Polarization model to be used. Options `1` and `2`
        refer to :func:`~sionna.rt.antenna.polarization_model_1`
        and :func:`~sionna.rt.antenna.polarization_model_2`,
        respectively.
        Defaults to `2`.

    dtype : tf.complex64 or tf.complex128
        Datatype.
        Defaults to `tf.complex64`.

    Output
    ------
    c_theta: array_like, complex
        Zenith pattern

    c_phi: array_like, complex
        Azimuth pattern


    .. figure:: ../figures/hw_dipole_pattern.png
        :align: center
    """
    rdtype = dtype.real_dtype
    k = tf.cast(np.sqrt(1.643), rdtype)
    theta = tf.cast(theta, rdtype)
    phi = tf.cast(phi, rdtype)
    slant_angle = tf.cast(slant_angle, rdtype)
    if not theta.shape == phi.shape:
        raise ValueError("theta and phi must have the same shape.")
    if polarization_model not in [1, 2]:
        raise ValueError("polarization_model must be 1 or 2")
    c = k * tf.math.divide_no_nan(tf.cos(PI / 2 * tf.cos(theta)), tf.sin(theta))
    c = tf.complex(c, tf.zeros_like(c))
    if polarization_model == 1:
        return polarization_model_1(c, theta, phi, slant_angle)
    else:
        return polarization_model_2(c, slant_angle)


def tr38901_pattern(theta, phi, slant_angle=0.0,
                    polarization_model=2, dtype=tf.complex64):
    r"""
    Antenna pattern from 3GPP TR 38.901 (Table 7.3-1) [TR38901]_

    Input
    -----
    theta: array_like, float
        Zenith angles wrapped within [0,pi] [rad]

    phi: array_like, float
        Azimuth angles wrapped within [-pi, pi) [rad]

    slant_angle: float
        Slant angle of the linear polarization [rad].
        A slant angle of zero means vertical polarization.

    polarization_model: int, one of [1,2]
        Polarization model to be used. Options `1` and `2`
        refer to :func:`~sionna.rt.antenna.polarization_model_1`
        and :func:`~sionna.rt.antenna.polarization_model_2`,
        respectively.
        Defaults to `2`.

    dtype : tf.complex64 or tf.complex128
        Datatype.
        Defaults to `tf.complex64`.

    Output
    ------
    c_theta: array_like, complex
        Zenith pattern

    c_phi: array_like, complex
        Azimuth pattern


    .. figure:: ../figures/tr38901_pattern.png
        :align: center
    """
    rdtype = dtype.real_dtype
    theta = tf.cast(theta, rdtype)
    phi = tf.cast(phi, rdtype)
    slant_angle = tf.cast(slant_angle, rdtype)

    # Wrap phi to [-PI,PI]
    phi = tf.math.floormod(phi + PI, 2 * PI) - PI

    if not theta.shape == phi.shape:
        raise ValueError("theta and phi must have the same shape.")
    if polarization_model not in [1, 2]:
        raise ValueError("polarization_model must be 1 or 2")
    theta_3db = phi_3db = tf.cast(65 / 180 * PI, rdtype)
    a_max = sla_v = 30
    g_e_max = 8
    a_v = -tf.minimum(12 * ((theta - PI / 2) / theta_3db) ** 2, sla_v)
    a_h = -tf.minimum(12 * (phi / phi_3db) ** 2, a_max)
    a_db = -tf.minimum(-(a_v + a_h), a_max) + g_e_max
    a = 10 ** (a_db / 10)
    c = tf.complex(tf.sqrt(a), tf.zeros_like(a))
    if polarization_model == 1:
        return polarization_model_1(c, theta, phi, slant_angle)
    else:
        return polarization_model_2(c, slant_angle)


########## CHANNEL SPECIFIC FUNCTIONS ##############
def insert_dims(tensor, num_dims, axis=-1):
    """Adds multiple length-one dimensions to a tensor.

    This operation is an extension to TensorFlow`s ``expand_dims`` function.
    It inserts ``num_dims`` dimensions of length one starting from the
    dimension ``axis`` of a ``tensor``. The dimension
    index follows Python indexing rules, i.e., zero-based, where a negative
    index is counted backward from the end.

    Args:
        tensor : A tensor.
        num_dims (int) : The number of dimensions to add.
        axis : The dimension index at which to expand the
               shape of ``tensor``. Given a ``tensor`` of `D` dimensions,
               ``axis`` must be within the range `[-(D+1), D]` (inclusive).

    Returns:
        A tensor with the same data as ``tensor``, with ``num_dims`` additional
        dimensions inserted at the index specified by ``axis``.
    """
    msg = "`num_dims` must be nonnegative."
    tf.debugging.assert_greater_equal(num_dims, 0, msg)

    rank = tf.rank(tensor)
    msg = "`axis` is out of range `[-(D+1), D]`)"
    tf.debugging.assert_less_equal(axis, rank, msg)
    tf.debugging.assert_greater_equal(axis, -(rank+1), msg)

    axis = axis if axis>=0 else rank+axis+1
    shape = tf.shape(tensor)
    new_shape = tf.concat([shape[:axis],
                           tf.ones([num_dims], tf.int32),
                           shape[axis:]], 0)
    output = tf.reshape(tensor, new_shape)

    return output

def expand_to_rank(tensor, target_rank, axis=-1):
    """Inserts as many axes to a tensor as needed to achieve a desired rank.

    This operation inserts additional dimensions to a ``tensor`` starting at
    ``axis``, so that so that the rank of the resulting tensor has rank
    ``target_rank``. The dimension index follows Python indexing rules, i.e.,
    zero-based, where a negative index is counted backward from the end.

    Args:
        tensor : A tensor.
        target_rank (int) : The rank of the output tensor.
            If ``target_rank`` is smaller than the rank of ``tensor``,
            the function does nothing.
        axis (int) : The dimension index at which to expand the
               shape of ``tensor``. Given a ``tensor`` of `D` dimensions,
               ``axis`` must be within the range `[-(D+1), D]` (inclusive).

    Returns:
        A tensor with the same data as ``tensor``, with
        ``target_rank``- rank(``tensor``) additional dimensions inserted at the
        index specified by ``axis``.
        If ``target_rank`` <= rank(``tensor``), ``tensor`` is returned.
    """
    num_dims = tf.maximum(target_rank - tf.rank(tensor), 0)
    output = insert_dims(tensor, num_dims, axis)

    return output


def subcarrier_frequencies(num_subcarriers, subcarrier_spacing,
                           dtype=tf.complex64):
    # pylint: disable=line-too-long
    r"""
    Compute the baseband frequencies of ``num_subcarrier`` subcarriers spaced by
    ``subcarrier_spacing``, i.e.,


    Input
    ------
    num_subcarriers : int
        Number of subcarriers

    subcarrier_spacing : float
        Subcarrier spacing [Hz]

    dtype : tf.DType
        Datatype to use for internal processing and output.
        If a complex datatype is provided, the corresponding precision of
        real components is used.
        Defaults to `tf.complex64` (`tf.float32`).

    Output
    ------
        frequencies : [``num_subcarrier``], tf.float
            Baseband frequencies of subcarriers
    """

    if dtype.is_complex:
        real_dtype = dtype.real_dtype
    elif dtype.if_floating:
        real_dtype = dtype
    else:
        raise AssertionError("dtype must be a complex or floating datatype")

    if tf.equal(tf.math.floormod(num_subcarriers, 2), 0):
        start=-num_subcarriers/2
        limit=num_subcarriers/2
    else:
        start=-(num_subcarriers-1)/2
        limit=(num_subcarriers-1)/2+1

    frequencies = tf.range( start=start,
                            limit=limit,
                            dtype=real_dtype)
    frequencies = frequencies*subcarrier_spacing
    return frequencies


def cir_to_ofdm_channel(frequencies, a, tau, normalize=False):
    # pylint: disable=line-too-long
    r"""
    Compute the frequency response of the channel at ``frequencies``.

    Given a channel impulse response
    :math:`(a_{m}, \tau_{m}), 0 \leq m \leq M-1` (inputs ``a`` and ``tau``),
    the channel frequency response for the frequency :math:`f`
    is computed as follows:

    .. math::
        \widehat{h}(f) = \sum_{m=0}^{M-1} a_{m} e^{-j2\pi f \tau_{m}}

    Input
    ------
    frequencies : [fft_size], tf.float
        Frequencies at which to compute the channel response

    a : [batch size, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps], tf.complex
        Path coefficients

    tau : [batch size, num_rx, num_tx, num_paths] or [batch size, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths], tf.float
        Path delays

    normalize : bool
        If set to `True`, the channel is normalized over the resource grid
        to ensure unit average energy per resource element. Defaults to `False`.

    Output
    -------
    h_f : [batch size, num_rx, num_rx_ant, num_tx, num_tx_ant, num_time_steps, fft_size], tf.complex
        Channel frequency responses at ``frequencies``
    """

    real_dtype = tau.dtype

    if len(tau.shape) == 4:
        # Expand dims to broadcast with h. Add the following dimensions:
        #  - number of rx antennas (2)
        #  - number of tx antennas (4)
        tau = tf.expand_dims(tf.expand_dims(tau, axis=2), axis=4)
        # Broadcast is not supported yet by TF for such high rank tensors.
        # We therefore do part of it manually
        tau = tf.tile(tau, [1, 1, 1, 1, a.shape[4], 1])

    # Add a time samples dimension for broadcasting
    tau = tf.expand_dims(tau, axis=6)

    # Bring all tensors to broadcastable shapes
    tau = tf.expand_dims(tau, axis=-1)
    h = tf.expand_dims(a, axis=-1)
    frequencies = expand_to_rank(frequencies, tf.rank(tau), axis=0)

    ## Compute the Fourier transforms of all cluster taps
    # Exponential component
    e = tf.exp(tf.complex(tf.constant(0, real_dtype),
        -2*PI*frequencies*tau))
    h_f = h*e
    # Sum over all clusters to get the channel frequency responses
    h_f = tf.reduce_sum(h_f, axis=-3)

    if normalize:
        # Normalization is performed such that for each batch example and
        # link the energy per resource grid is one.
        # Average over TX antennas, RX antennas, OFDM symbols and
        # subcarriers.
        c = tf.reduce_mean( tf.square(tf.abs(h_f)), axis=(2,4,5,6),
                            keepdims=True)
        c = tf.complex(tf.sqrt(c), tf.constant(0., real_dtype))
        h_f = tf.math.divide_no_nan(h_f, c)

    return h_f
