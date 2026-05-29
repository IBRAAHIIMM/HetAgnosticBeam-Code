import numpy as np

def polar2cartesian(polar_coord):
    r, phi, theta = polar_coord[:, 0:1], polar_coord[:, 1:2], polar_coord[:, 2:3]
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return np.hstack([x, y, z])


def cartesian2polar(cart_coord):
    """

    :param cart_coord:
    :return:
    """
    x, y, z = cart_coord[:, 0:1], cart_coord[:, 1:2], cart_coord[:, 2:3]
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    phi = np.arctan2(y, x)  # Azimuth [-pi, pi]
    theta = np.arccos(z / r)  # Elevation [0, pi]
    polar_coord = np.hstack([r, phi, theta])
    return polar_coord


def Rx(gamma):
    """ Rotation matrix around x-axis by angle gamma. """
    return np.array([
        [1, 0, 0],
        [0, np.cos(gamma), -np.sin(gamma)],
        [0, np.sin(gamma), np.cos(gamma)]
    ])


def Ry(beta):
    """ Rotation matrix around y-axis by angle beta. """
    return np.array([
        [np.cos(beta), 0, np.sin(beta)],
        [0, 1, 0],
        [-np.sin(beta), 0, np.cos(beta)]
    ])


def Rz(alpha):
    """ Rotation matrix around z-axis by angle alpha. """
    return np.array([
        [np.cos(alpha), -np.sin(alpha), 0],
        [np.sin(alpha), np.cos(alpha), 0],
        [0, 0, 1]
    ])


def R(alpha, beta, gamma):
    """Composite rotation matrix for rotation of Sionna
    """
    return Rz(alpha) @ Ry(beta) @Rx(gamma)


################# Original functions ###################

def global2local(global_polar, alpha, beta, gamma):
    """
    Transform local polar coordinates to global polar coordinates using a rotation defined by angles alpha, beta, gamma.

    Parameters:
        local_polar (np.ndarray): Array of shape (N, 3) with polar coordinates (r, phi, theta).
        alpha, beta, gamma (float): Rotation angles in radians.

    Returns:
        global_polar (np.ndarray): Transformed global polar coordinates.
    """
    global_cart = polar2cartesian(global_polar)

    actual_local = np.transpose(R(alpha, beta, gamma).T @ np.transpose(global_cart))
    local_polar = cartesian2polar(actual_local)
    return local_polar


def local2global(local_polar, alpha, beta, gamma):
    """
    Transform local polar coordinates to global polar coordinates using a rotation defined by angles alpha, beta, gamma.

    Parameters:
        local_polar (np.ndarray): Array of shape (N, 3) with polar coordinates (r, phi, theta).
        alpha, beta, gamma (float): Rotation angles in radians.

    Returns:
        global_polar (np.ndarray): Transformed global polar coordinates.
    """
    local_cart = polar2cartesian(local_polar)

    actual_global = np.transpose(R(alpha, beta, gamma) @ np.transpose(local_cart))
    global_polar = cartesian2polar(actual_global)
    return global_polar

def theta_hat(thetas,phis):
    """
    
    :param thetas: in radians
    :param phis: in radians
    :return: 
    """
    try:
        N = len(thetas)
    except:
        N = thetas.shape[0]

    theta_hat = np.zeros((N,3))
    theta_hat[:,0] = np.cos(thetas)*np.cos(phis)
    theta_hat[:,1] = np.cos(thetas)*np.sin(phis)
    theta_hat[:,2] = -np.sin(thetas)
    
    return theta_hat

def phi_hat(thetas,phis):
    """
    :param thetas: in radians
    :param phis: in radians
    :return: 
    """
    try:
        N = len(thetas)
    except:
        N = thetas.shape[0]

    phi_hat = np.zeros((N,3))
    phi_hat[:,0] = -np.sin(phis)
    phi_hat[:,1] = np.cos(phis)
    
    return phi_hat

def r_hat(r,thetas,phis):
    """
    :param thetas: in radians
    :param phis: in radians
    :return: 
    """
    try:
        N = len(thetas)
    except:
        N = thetas.shape[0]

    r_hat = np.zeros((N,3))
    
    r_hat[:,0] = r*np.sin(thetas)*np.cos(phis)
    r_hat[:,1] = r*np.sin(thetas)*np.sin(phis)
    r_hat[:,2] = r*np.cos(thetas)
    
    return r_hat


def gram_matrix(psi):
    """
    
    :param psi: in radians
    :return: 
    """
    
    return np.array([[np.cos(psi),-np.sin(psi)],[np.sin(psi),np.cos(psi)]])

def T(theta,phi,alpha,beta,gamma):
    
    """
    Generates the transformation matrix of antenna gain pattern in local spherical coordinates to the global spherical coordinates.
    2X2 matrix
    :param theta: 
    :param phi: 
    :param alpha: 
    :param beta: 
    :param gamma: 
    :return:
    """
    global_polar = np.array([[1,phi,theta]]) #unit vector
    local_polar = global2local(global_polar,alpha,beta,gamma)
    
    _,phi_prime,theta_prime = local_polar[:,0],local_polar[:,1],local_polar[:,2]
    
    theta_unit_prime = theta_hat(theta_prime,phi_prime).T
    phi_unit_prime = phi_hat(theta_prime,phi_prime).T
    
    theta_unit = theta_hat(global_polar[:,2],global_polar[:,1]).T
    phi_unit = phi_hat(global_polar[:,2],global_polar[:,1]).T
    
    T = np.zeros((2,2))
    R_matrix = R(alpha,beta,gamma)

    # print(T.shape)
    # print(R_T.shape)
    
    T[0,0] = np.squeeze(theta_unit.T@R_matrix@theta_unit_prime)
    T[0,1] = np.squeeze(theta_unit.T@R_matrix@phi_unit_prime)
    T[1,0] = np.squeeze(phi_unit.T@R_matrix@theta_unit_prime)
    T[1,1] = np.squeeze(phi_unit.T@R_matrix@phi_unit_prime)
    
    return T