"""Resource-configured lexical backends shared across language packs."""
import importlib.util
from pathlib import Path
from threading import Lock


class NativeHunspell:
    """Pinned native backend for dictionaries using unsupported Python features."""
    def __init__(self, root, config):
        import ctypes
        import hashlib
        import weakref
        library=Path(config['library'])
        if not library.is_absolute():library=root/library
        if hashlib.sha256(library.read_bytes()).hexdigest()!=config['sha256']:
            raise ValueError('Native Hunspell library checksum mismatch')
        lib=ctypes.CDLL(str(library))
        lib.Hunspell_create.argtypes=[ctypes.c_char_p,ctypes.c_char_p]
        lib.Hunspell_create.restype=ctypes.c_void_p
        lib.Hunspell_destroy.argtypes=[ctypes.c_void_p]
        lib.Hunspell_destroy.restype=None
        lib.Hunspell_get_dic_encoding.argtypes=[ctypes.c_void_p]
        lib.Hunspell_get_dic_encoding.restype=ctypes.c_char_p
        lib.Hunspell_spell.argtypes=[ctypes.c_void_p,ctypes.c_char_p]
        lib.Hunspell_spell.restype=ctypes.c_int
        self.lib=lib;self.handle=lib.Hunspell_create(str(root/'index.aff').encode(),str(root/'index.dic').encode())
        if not self.handle:raise ValueError('Native Hunspell initialization failed')
        self.encoding=lib.Hunspell_get_dic_encoding(self.handle).decode('ascii')
        self._finalize=weakref.finalize(self,lib.Hunspell_destroy,self.handle)
        self.lock=Lock()

    def lookup(self, word):
        if '\0' in word:return False
        try:encoded=word.encode(self.encoding)
        except UnicodeEncodeError:return False
        with self.lock:return bool(self.lib.Hunspell_spell(self.handle,encoded))


def is_lexical_word(text, internal_characters=()):
    """Allow explicitly configured internal orthographic joiners, never spaces."""
    if text.isalpha():return True
    if not text or not text[0].isalpha() or not text[-1].isalpha():return False
    allowed=set(internal_characters)
    return all(c.isalpha() or (c in allowed and 0<i<len(text)-1 and text[i-1].isalpha() and text[i+1].isalpha()) for i,c in enumerate(text))


class SerializedDictionary:
    """Guard a native dictionary handle that cannot be shared across threads."""
    def __init__(self, lookup):
        self._lookup = lookup
        self._lock = Lock()

    def lookup(self, word):
        with self._lock:
            return self._lookup(word)



def load_dictionary(root, config):
    if config.get('backend')=='hunspell_native':return NativeHunspell(root,config)
    if config.get('backend', 'hunspell') == 'hunspell':
        from spylls.hunspell import Dictionary
        return Dictionary.from_files(str(root / 'index'))
    if config['backend'] == 'voikko':
        spec = importlib.util.spec_from_file_location('dala_voikko', root / config['python_binding'])
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        import ctypes
        for library in config.get('preload_libraries', []):
            ctypes.CDLL(str(root / library), mode=ctypes.RTLD_GLOBAL)
        module.Voikko.setLibrarySearchPath(str(root / config['library_directory']))
        engine = module.Voikko(config['language'], path=str(root / config['dictionary_directory']))
        return SerializedDictionary(engine.spell)
    raise ValueError('Unsupported lexical backend')
