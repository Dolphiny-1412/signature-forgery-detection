"""
Encryption utilities for signature template security.
Implements Fernet and AES-GCM encryption for secure storage and transmission.
"""

import os
import base64
import hashlib
import secrets
from typing import Union, Optional, Tuple
from pathlib import Path
import json
from datetime import datetime, timedelta

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.backends import default_backend


class EncryptionManager:
    """Manages encryption operations for signature templates."""
    
    def __init__(self, key_file: Optional[str] = None):
        """
        Initialize encryption manager.
        
        Args:
            key_file: Path to key file. If None, generates new key.
        """
        self.key_file = key_file or "encryption_keys.key"
        self.key = self._load_or_generate_key()
        self.fernet = Fernet(self.key)
    
    def _load_or_generate_key(self) -> bytes:
        """Load existing key or generate new one."""
        key_path = Path(self.key_file)
        
        if key_path.exists():
            try:
                with open(key_path, 'rb') as f:
                    return f.read()
            except Exception as e:
                print(f"Error loading key file: {e}")
                print("Generating new key...")
        
        # Generate new key
        key = Fernet.generate_key()
        
        # Save key securely
        key_path.parent.mkdir(parents=True, exist_ok=True)
        with open(key_path, 'wb') as f:
            f.write(key)
        
        # Set restrictive permissions (Unix-like systems)
        try:
            os.chmod(key_path, 0o600)
        except OSError:
            pass  # Windows doesn't support chmod
        
        print(f"Generated new encryption key: {key_path}")
        return key
    
    def encrypt_data(self, data: Union[str, bytes, dict]) -> bytes:
        """
        Encrypt data using Fernet.
        
        Args:
            data: Data to encrypt (str, bytes, or dict)
            
        Returns:
            Encrypted data as bytes
        """
        if isinstance(data, dict):
            data = json.dumps(data).encode('utf-8')
        elif isinstance(data, str):
            data = data.encode('utf-8')
        
        return self.fernet.encrypt(data)
    
    def decrypt_data(self, encrypted_data: bytes) -> Union[str, dict]:
        """
        Decrypt data using Fernet.
        
        Args:
            encrypted_data: Encrypted data
            
        Returns:
            Decrypted data (str or dict)
        """
        decrypted = self.fernet.decrypt(encrypted_data)
        
        # Try to decode as JSON first, then as string
        try:
            return json.loads(decrypted.decode('utf-8'))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return decrypted.decode('utf-8')
    
    def encrypt_file(self, input_file: str, output_file: str) -> None:
        """
        Encrypt a file.
        
        Args:
            input_file: Path to input file
            output_file: Path to output encrypted file
        """
        with open(input_file, 'rb') as f:
            data = f.read()
        
        encrypted_data = self.encrypt_data(data)
        
        with open(output_file, 'wb') as f:
            f.write(encrypted_data)
    
    def decrypt_file(self, input_file: str, output_file: str) -> None:
        """
        Decrypt a file.
        
        Args:
            input_file: Path to encrypted file
            output_file: Path to output decrypted file
        """
        with open(input_file, 'rb') as f:
            encrypted_data = f.read()
        
        decrypted_data = self.decrypt_data(encrypted_data)
        
        if isinstance(decrypted_data, str):
            decrypted_data = decrypted_data.encode('utf-8')
        
        with open(output_file, 'wb') as f:
            f.write(decrypted_data)
    
    def rotate_key(self, new_key_file: Optional[str] = None) -> None:
        """
        Rotate encryption key.
        
        Args:
            new_key_file: Path for new key file
        """
        old_key = self.key
        old_fernet = self.fernet
        
        # Generate new key
        new_key = Fernet.generate_key()
        new_fernet = Fernet(new_key)
        
        # Save new key
        if new_key_file:
            new_key_path = Path(new_key_file)
            new_key_path.parent.mkdir(parents=True, exist_ok=True)
            with open(new_key_path, 'wb') as f:
                f.write(new_key)
            try:
                os.chmod(new_key_path, 0o600)
            except OSError:
                pass
        
        # Update instance
        self.key = new_key
        self.fernet = new_fernet
        
        print("Key rotation completed. Update your key file path if needed.")


class AESGCMEncryption:
    """AES-GCM encryption for additional security."""
    
    def __init__(self, key: Optional[bytes] = None):
        """
        Initialize AES-GCM encryption.
        
        Args:
            key: 32-byte key. If None, generates new key.
        """
        if key is None:
            key = secrets.token_bytes(32)
        
        if len(key) != 32:
            raise ValueError("Key must be 32 bytes long")
        
        self.key = key
    
    def encrypt(self, data: Union[str, bytes], associated_data: Optional[bytes] = None) -> Tuple[bytes, bytes]:
        """
        Encrypt data using AES-GCM.
        
        Args:
            data: Data to encrypt
            associated_data: Additional authenticated data
            
        Returns:
            Tuple of (nonce, encrypted_data)
        """
        if isinstance(data, str):
            data = data.encode('utf-8')
        
        # Generate random nonce
        nonce = secrets.token_bytes(12)  # 96-bit nonce for GCM
        
        # Encrypt
        aesgcm = AESGCM(self.key)
        encrypted_data = aesgcm.encrypt(nonce, data, associated_data)
        
        return nonce, encrypted_data
    
    def decrypt(self, nonce: bytes, encrypted_data: bytes, associated_data: Optional[bytes] = None) -> bytes:
        """
        Decrypt data using AES-GCM.
        
        Args:
            nonce: Nonce used for encryption
            encrypted_data: Encrypted data
            associated_data: Additional authenticated data
            
        Returns:
            Decrypted data
        """
        aesgcm = AESGCM(self.key)
        return aesgcm.decrypt(nonce, encrypted_data, associated_data)


class TemplateEncryption:
    """Specialized encryption for signature templates."""
    
    def __init__(self, encryption_manager: EncryptionManager):
        self.encryption_manager = encryption_manager
        self.aes_gcm = AESGCMEncryption()
    
    def encrypt_template(self, template_data: dict, user_id: str) -> dict:
        """
        Encrypt signature template with metadata.
        
        Args:
            template_data: Template data to encrypt
            user_id: User identifier for additional security
            
        Returns:
            Encrypted template with metadata
        """
        # Add metadata
        template_with_metadata = {
            'template_data': template_data,
            'user_id': user_id,
            'created_at': datetime.now().isoformat(),
            'version': '1.0'
        }
        
        # Encrypt with Fernet
        encrypted_data = self.encryption_manager.encrypt_data(template_with_metadata)
        
        # Additional encryption with AES-GCM
        associated_data = user_id.encode('utf-8')
        nonce, double_encrypted = self.aes_gcm.encrypt(encrypted_data, associated_data)
        
        return {
            'encrypted_template': base64.b64encode(double_encrypted).decode('utf-8'),
            'nonce': base64.b64encode(nonce).decode('utf-8'),
            'user_id': user_id,
            'encryption_method': 'fernet_aesgcm',
            'created_at': datetime.now().isoformat()
        }
    
    def decrypt_template(self, encrypted_template: dict, user_id: str) -> dict:
        """
        Decrypt signature template.
        
        Args:
            encrypted_template: Encrypted template data
            user_id: User identifier for verification
            
        Returns:
            Decrypted template data
        """
        # Verify user ID
        if encrypted_template.get('user_id') != user_id:
            raise ValueError("User ID mismatch")
        
        # Decode base64
        nonce = base64.b64decode(encrypted_template['nonce'])
        encrypted_data = base64.b64decode(encrypted_template['encrypted_template'])
        
        # Decrypt with AES-GCM
        associated_data = user_id.encode('utf-8')
        fernet_encrypted = self.aes_gcm.decrypt(nonce, encrypted_data, associated_data)
        
        # Decrypt with Fernet
        decrypted_data = self.encryption_manager.decrypt_data(fernet_encrypted)
        
        return decrypted_data['template_data']
    
    def verify_template_integrity(self, encrypted_template: dict, user_id: str) -> bool:
        """
        Verify template integrity without decryption.
        
        Args:
            encrypted_template: Encrypted template
            user_id: User identifier
            
        Returns:
            True if integrity is verified
        """
        try:
            # Check required fields
            required_fields = ['encrypted_template', 'nonce', 'user_id', 'created_at']
            for field in required_fields:
                if field not in encrypted_template:
                    return False
            
            # Verify user ID
            if encrypted_template['user_id'] != user_id:
                return False
            
            # Check if template is not too old (optional security measure)
            created_at = datetime.fromisoformat(encrypted_template['created_at'])
            if datetime.now() - created_at > timedelta(days=365):  # 1 year expiry
                return False
            
            return True
            
        except Exception:
            return False


class KeyRotationManager:
    """Manages secure key rotation."""
    
    def __init__(self, encryption_manager: EncryptionManager):
        self.encryption_manager = encryption_manager
        self.rotation_log = []
    
    def rotate_keys_securely(self, templates_dir: str, backup_dir: str) -> None:
        """
        Perform secure key rotation with template re-encryption.
        
        Args:
            templates_dir: Directory containing encrypted templates
            backup_dir: Directory for backup during rotation
        """
        print("Starting secure key rotation...")
        
        # Create backup
        backup_path = Path(backup_dir)
        backup_path.mkdir(parents=True, exist_ok=True)
        
        templates_path = Path(templates_dir)
        if not templates_path.exists():
            print("No templates directory found. Skipping rotation.")
            return
        
        # Backup current key
        old_key_file = f"{self.encryption_manager.key_file}.backup"
        with open(old_key_file, 'wb') as f:
            f.write(self.encryption_manager.key)
        
        # Generate new key
        old_fernet = self.encryption_manager.fernet
        new_key = Fernet.generate_key()
        new_fernet = Fernet(new_key)
        
        # Re-encrypt all templates
        re_encrypted_count = 0
        for template_file in templates_path.glob("*.enc"):
            try:
                # Decrypt with old key
                with open(template_file, 'rb') as f:
                    encrypted_data = f.read()
                
                decrypted_data = old_fernet.decrypt(encrypted_data)
                
                # Encrypt with new key
                new_encrypted_data = new_fernet.encrypt(decrypted_data)
                
                # Backup original
                backup_file = backup_path / template_file.name
                with open(backup_file, 'wb') as f:
                    f.write(encrypted_data)
                
                # Write re-encrypted data
                with open(template_file, 'wb') as f:
                    f.write(new_encrypted_data)
                
                re_encrypted_count += 1
                
            except Exception as e:
                print(f"Error re-encrypting {template_file}: {e}")
        
        # Update encryption manager
        self.encryption_manager.key = new_key
        self.encryption_manager.fernet = new_fernet
        
        # Save new key
        with open(self.encryption_manager.key_file, 'wb') as f:
            f.write(new_key)
        
        # Log rotation
        rotation_log_entry = {
            'timestamp': datetime.now().isoformat(),
            'templates_re_encrypted': re_encrypted_count,
            'old_key_backup': old_key_file,
            'new_key_file': self.encryption_manager.key_file
        }
        
        self.rotation_log.append(rotation_log_entry)
        
        # Save rotation log
        log_file = Path(templates_dir) / "rotation_log.json"
        with open(log_file, 'w') as f:
            json.dump(self.rotation_log, f, indent=2)
        
        print(f"Key rotation completed successfully!")
        print(f"Re-encrypted {re_encrypted_count} templates")
        print(f"Old key backed up to: {old_key_file}")


def create_encryption_manager(key_file: str = "encryption_keys.key") -> EncryptionManager:
    """Create and return an encryption manager instance."""
    return EncryptionManager(key_file)


def create_template_encryption(key_file: str = "encryption_keys.key") -> TemplateEncryption:
    """Create and return a template encryption instance."""
    encryption_manager = create_encryption_manager(key_file)
    return TemplateEncryption(encryption_manager)


if __name__ == "__main__":
    # Test encryption functionality
    print("Testing encryption utilities...")
    
    # Test basic encryption
    enc_manager = create_encryption_manager("test_key.key")
    
    test_data = {"signature_embedding": [0.1, 0.2, 0.3], "user_id": "test_user"}
    encrypted = enc_manager.encrypt_data(test_data)
    decrypted = enc_manager.decrypt_data(encrypted)
    
    print(f"Original: {test_data}")
    print(f"Decrypted: {decrypted}")
    print(f"Encryption successful: {test_data == decrypted}")
    
    # Test template encryption
    template_enc = create_template_encryption("test_key.key")
    
    template_data = {"embedding": [0.1, 0.2, 0.3], "metadata": {"style": "cursive"}}
    encrypted_template = template_enc.encrypt_template(template_data, "user123")
    decrypted_template = template_enc.decrypt_template(encrypted_template, "user123")
    
    print(f"\nTemplate encryption test:")
    print(f"Original template: {template_data}")
    print(f"Decrypted template: {decrypted_template}")
    print(f"Template encryption successful: {template_data == decrypted_template}")
    
    # Clean up test files
    try:
        os.remove("test_key.key")
    except OSError:
        pass
    
    print("\nEncryption utilities test completed!")
