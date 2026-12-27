
import hashlib
import secrets


def generate_token():
    """Generate a secure random bearer token."""
    return secrets.token_urlsafe(32)


def hash_token(token: str):
    """Store only the token hash in the database."""
    return hashlib.sha256(token.encode()).hexdigest()


def hash_password(password: str):
    """Hash passwords using PBKDF2."""
    salt = secrets.token_bytes(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt,
        600000
    )

    return salt.hex() + ":" + password_hash.hex()


def verify_password(password: str, stored_hash: str):
    """Verify a password against its stored hash."""
    try:
        salt_hex, expected_hash = stored_hash.split(":")
        salt = bytes.fromhex(salt_hex)

        actual_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode(),
            salt,
            600000
        )

        return secrets.compare_digest(
            actual_hash.hex(),
            expected_hash
        )

    except (ValueError, TypeError):
        return False
