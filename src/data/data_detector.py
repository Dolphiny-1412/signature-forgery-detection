"""
Automatic data detection for signature verification training.
Searches for signature images and automatically detects data structure.
"""

import os
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import glob


class SignatureDataDetector:
    """Automatically detects signature data locations and structure."""
    
    # Common directory names for genuine signatures
    GENUINE_DIR_NAMES = [
        'full_org', 'genuine', 'original', 'real', 'authentic', 
        'true', 'valid', 'org', 'sign', 'signatures'
    ]
    
    # Common directory names for forgery signatures
    FORGERY_DIR_NAMES = [
        'full_forg', 'forgery', 'forged', 'fake', 'forg',
        'skilled', 'random', 'spurious', 'false'
    ]
    
    # Common image extensions
    IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif']
    
    # Common data directory locations to search
    COMMON_LOCATIONS = [
        'training_data/signatures',
        'datasets/consolidated',
        'data/signatures',
        'signatures',
        'dataset',
        'data',
        'images',
        'content/datasets/consolidated',  # Google Colab
        '/content/datasets/consolidated'  # Google Colab absolute
    ]
    
    def __init__(self, root_dir: Optional[str] = None):
        """
        Initialize data detector.
        
        Args:
            root_dir: Root directory to search from (default: current working directory)
        """
        if root_dir is None:
            root_dir = os.getcwd()
        self.root_dir = Path(root_dir)
    
    def find_image_files(self, directory: Path) -> List[Path]:
        """Find all image files in a directory recursively."""
        image_files = []
        for ext in self.IMAGE_EXTENSIONS:
            # Search for both lowercase and uppercase extensions
            image_files.extend(directory.rglob(f'*{ext}'))
            image_files.extend(directory.rglob(f'*{ext.upper()}'))
        return image_files
    
    def detect_data_structure(self, directory: Path) -> Optional[Dict]:
        """
        Detect data structure in a directory.
        
        Returns:
            Dictionary with 'genuine_dir', 'forgery_dir', 'structure_type', 'counts'
            or None if no valid structure found
        """
        if not directory.exists():
            return None
        
        genuine_dir = None
        forgery_dir = None
        structure_type = None
        
        # Strategy 1: Check for standard structure (full_org/full_forg)
        full_org = directory / 'full_org'
        full_forg = directory / 'full_forg'
        
        if full_org.exists() and full_forg.exists():
            genuine_files = self.find_image_files(full_org)
            forgery_files = self.find_image_files(full_forg)
            
            if len(genuine_files) > 0 or len(forgery_files) > 0:
                return {
                    'genuine_dir': str(full_org),
                    'forgery_dir': str(full_forg),
                    'structure_type': 'standard',
                    'genuine_count': len(genuine_files),
                    'forgery_count': len(forgery_files),
                    'base_dir': str(directory)
                }
        
        # Strategy 2: Check for genuine/forgery directories
        for gen_name in self.GENUINE_DIR_NAMES:
            for forg_name in self.FORGERY_DIR_NAMES:
                gen_dir = directory / gen_name
                forg_dir = directory / forg_name
                
                if gen_dir.exists() or forg_dir.exists():
                    genuine_files = self.find_image_files(gen_dir) if gen_dir.exists() else []
                    forgery_files = self.find_image_files(forg_dir) if forg_dir.exists() else []
                    
                    if len(genuine_files) > 0 or len(forgery_files) > 0:
                        return {
                            'genuine_dir': str(gen_dir) if gen_dir.exists() else None,
                            'forgery_dir': str(forg_dir) if forg_dir.exists() else None,
                            'structure_type': 'named_dirs',
                            'genuine_count': len(genuine_files),
                            'forgery_count': len(forgery_files),
                            'base_dir': str(directory)
                        }
        
        # Strategy 3: Check if directory contains images directly (flat structure)
        all_images = self.find_image_files(directory)
        if len(all_images) > 0:
            # Try to classify by filename
            genuine_files = []
            forgery_files = []
            
            for img_path in all_images:
                filename_lower = img_path.name.lower()
                path_lower = str(img_path).lower()
                
                # Check for forgery indicators
                is_forgery = any(keyword in filename_lower or keyword in path_lower 
                               for keyword in ['forgery', 'forged', 'fake', 'forg', 'skilled'])
                
                if is_forgery:
                    forgery_files.append(img_path)
                else:
                    genuine_files.append(img_path)
            
            if len(genuine_files) > 0 or len(forgery_files) > 0:
                return {
                    'genuine_dir': str(directory) if len(genuine_files) > 0 else None,
                    'forgery_dir': str(directory) if len(forgery_files) > 0 else None,
                    'structure_type': 'flat',
                    'genuine_count': len(genuine_files),
                    'forgery_count': len(forgery_files),
                    'base_dir': str(directory),
                    'genuine_files': [str(f) for f in genuine_files[:10]],  # Sample
                    'forgery_files': [str(f) for f in forgery_files[:10]]  # Sample
                }
        
        return None
    
    def search_for_data(self) -> Optional[Dict]:
        """
        Search for signature data in common locations.
        
        Returns:
            Dictionary with detected data structure or None
        """
        # Search in common locations
        for location in self.COMMON_LOCATIONS:
            search_path = self.root_dir / location
            if search_path.exists():
                result = self.detect_data_structure(search_path)
                if result:
                    result['detected_location'] = str(search_path)
                    return result
        
        # Search in current directory and subdirectories
        for depth in range(3):  # Search up to 3 levels deep
            for path in self.root_dir.rglob('*'):
                if path.is_dir() and depth == len(path.relative_to(self.root_dir).parts) - 1:
                    result = self.detect_data_structure(path)
                    if result and (result['genuine_count'] > 10 or result['forgery_count'] > 10):
                        result['detected_location'] = str(path)
                        return result
        
        return None
    
    def auto_detect_data_dir(self) -> Optional[str]:
        """
        Automatically detect the best data directory for training.
        
        Returns:
            Path to data directory or None if not found
        """
        result = self.search_for_data()
        if result:
            return result['base_dir']
        return None
    
    def get_detection_info(self) -> Dict:
        """
        Get detailed information about detected data.
        
        Returns:
            Dictionary with detection results and statistics
        """
        result = self.search_for_data()
        
        if result:
            return {
                'found': True,
                'data_dir': result['base_dir'],
                'genuine_dir': result['genuine_dir'],
                'forgery_dir': result['forgery_dir'],
                'structure_type': result['structure_type'],
                'genuine_count': result['genuine_count'],
                'forgery_count': result['forgery_count'],
                'total_count': result['genuine_count'] + result['forgery_count'],
                'detected_location': result.get('detected_location', result['base_dir'])
            }
        else:
            return {
                'found': False,
                'message': 'No signature data found. Please ensure data is in one of these locations:',
                'suggested_locations': self.COMMON_LOCATIONS
            }


def auto_detect_data_directory(root_dir: Optional[str] = None) -> Optional[str]:
    """
    Convenience function to automatically detect data directory.
    
    Args:
        root_dir: Root directory to search from
        
    Returns:
        Path to data directory or None
    """
    detector = SignatureDataDetector(root_dir)
    return detector.auto_detect_data_dir()


def get_data_info(root_dir: Optional[str] = None) -> Dict:
    """
    Get information about detected data.
    
    Args:
        root_dir: Root directory to search from
        
    Returns:
        Dictionary with data information
    """
    detector = SignatureDataDetector(root_dir)
    return detector.get_detection_info()


if __name__ == "__main__":
    # Test the data detector
    print("Searching for signature data...")
    print("=" * 60)
    
    detector = SignatureDataDetector()
    info = detector.get_detection_info()
    
    if info['found']:
        print("Data found!")
        print(f"  Location: {info['data_dir']}")
        print(f"  Structure: {info['structure_type']}")
        print(f"  Genuine signatures: {info['genuine_count']}")
        print(f"  Forgery signatures: {info['forgery_count']}")
        print(f"  Total: {info['total_count']}")
        print(f"  Genuine dir: {info['genuine_dir']}")
        print(f"  Forgery dir: {info['forgery_dir']}")
    else:
        print("No data found")
        print(f"  {info['message']}")
        for loc in info['suggested_locations']:
            print(f"    - {loc}")

