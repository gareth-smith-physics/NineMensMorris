"""
File: tablebase/endgame_lookup.py
Gareth Smith, 2025

EndgameLookup:
---------------
Compact lookup table for Nine Men's Morris 3v3 endgames, from the white perspective.
Stores:
  - keys  : np.int32 encoded board states
  - values: np.int16 encoding (outcome, best-piece, best-target)
  - unexplored_options: np.int8 counter
        *  >0   : number of predecessors still unexplored
        *   0   : fully explored
        *  -1   : processing in retrograde analysis completed

Design choices:
  - Arrays are always sorted by key. All operations use np.searchsorted
    for O(log n) lookup and O(n) insertion, which is acceptable for ~2.7M states.
  - Entries are encoded in 16 bits:
        [15:12] = constant header bit (1<<12)
        [11:10] = outcome in [-1,0,1] mapped to [1,2,3]
        [ 9: 5] = piece index (0-23)
        [ 4: 0] = target index (0-23)
"""


import numpy as np
from misc.helpers import *


class EndgameLookup:
    """
    Sorted-array lookup table storing the optimal outcome and move
    for each 3v3 endgame board (white to move).
    """
    def __init__(self) -> None:
        # Sorted arrays
        self.keys:np.ndarray[np.int32] = np.array([],dtype=np.int32)
        self.values:np.ndarray[np.int16] = np.array([],dtype=np.int16)
        self.unexplored_options:np.ndarray[np.int8] = np.array([],dtype=np.int8)

        # Load from disk if available
        self.ReadArray()


    # ------------------------------------------------------------------
    # Entry management
    # ------------------------------------------------------------------

    def AddEntry(self, key:np.int32, val:np.int16, ux:np.int8) -> bool:
        """
        Insert a new entry in sorted order.

        Parameters
        ----------
        key : encoded board state
        val : encoded outcome
        ux  : unexplored options counter

        Returns
        -------
        bool
            True if inserted, False if key already exists.
        """
        idx = np.searchsorted(self.keys, key)
        if idx < len(self.keys) and self.keys[idx] == key:
            return False
        self.keys = np.insert(self.keys,idx,key)
        self.values = np.insert(self.values,idx,val)
        self.unexplored_options = np.insert(self.unexplored_options,idx,ux)
        return True


    def ModifyEntry(self, key:np.int32, val:np.int16=None, ux:np.int8=None) -> bool:
        """
        Modify an existing entry in place.

        Parameters
        ----------
        key : board state of entry to modify
        val : new value encoding (optional)
        ux  : new unexplored count (optional)

        Returns
        -------
        bool
            True if modification applied, False if key not found.
        """
        idx = np.searchsorted(self.keys, key)
        if idx < len(self.keys) and self.keys[idx] == key:
            if val is not None:
                self.values[idx] = val
            if ux is not None:
                self.unexplored_options[idx] = ux
            return True
        return False


    def HasEntry(self, key:np.int32) -> bool:
        """
        Return True if `key` exists in the lookup table.
        """
        idx:int = np.searchsorted(self.keys, key)
        return True if (idx < len(self.keys) and self.keys[idx] == key) else False


    def GetEntry(self, key:np.int32) -> tuple[int,int,int]:
        """
        Return decoded (outcome, piece, target) for an entry, or None if missing.
        """
        idx:int = np.searchsorted(self.keys, key)
        val:np.int16 = self.values[idx] if (idx < len(self.keys) and self.keys[idx] == key) else None
        if val==None:
            return None
        else:
            return self.DecodeOutcome(val)


    def GetEntryUnexploredCount(self, key:np.int32) -> np.int8:
        """
        Return unexplored-options count for an entry, or None if key does not exist.
        """
        idx:int = np.searchsorted(self.keys, key)
        return self.unexplored_options[idx] if (idx < len(self.keys) and self.keys[idx] == key) else None


    def PrintStats(self) -> None:
        """
        Print basic table statistics.
        """
        total = 2691920  # Total number of 3v3 boards

        print(f'Entries: {len(self.keys)}')
        print(f'Unique: {len(set(self.keys))}')
        print(f'({(len(self.keys)/total*100):.4f}% of all endgames)')

        exp = len(list(filter(lambda x: x <= 0, self.unexplored_options)))
        print(f'Fully explored: {exp}')
        print(f'({(exp/total*100):.4f}% of all endgames)')

        proc = len(list(filter(lambda x: x <= -1, self.unexplored_options)))
        print(f'Processed: {proc}')
        print(f'({(proc/total*100):.4f}% of all endgames)')
        


    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def SaveArray(self, filename:str="resources/endgames.npz") -> None:
        """
        Save lookup table to a compressed file.
        """
        print(f'Saving lookup table to {filename}')
        np.savez_compressed(filename, keys=self.keys, values=self.values, ux=self.unexplored_options)



    def ReadArray(self, filename:str="resources/endgames.npz") -> bool:
        """
        Load lookup table from disk. If the file does not exist,
        keep the arrays empty.

        Returns
        -------
        bool
            True if loaded successfully; False otherwise.
        """
        try:
            with np.load(filename) as f:
                self.keys = f["keys"]
                self.values = f["values"]
                self.unexplored_options = f["ux"]
                return True
        except FileNotFoundError:
            return False
        

    # ------------------------------------------------------------------
    # Encoding utilities
    # ------------------------------------------------------------------


    def EncodeOutcome(self,outcome:int,piece:int,target:int) -> np.int16:
        """
        Pack (outcome, piece, target) into a 16-bit integer.

        outcome ∈ {-1,0,1} -> stored as {1,2,3}
        piece, target ∈ [0,23]

        Layout:
            [15:12]  constant '1'
            [11:10]  outcome+2
            [ 9: 5]  piece
            [ 4: 0]  target
        """
        return (1<<12) | ((outcome+2) << 10) | (piece << 5) | target
    

    def DecodeOutcome(self,val:np.int16) -> tuple[int,int,int]:
        """
        Decode a 16-bit entry into (outcome, piece, target).
        """
        outcome = ((val>>10)&(0b11)) - 2
        piece = (val>>5) & (0b11111)
        target = (val) & (0b11111)
        return (outcome,piece,target)
    

# ---------------------------------------------------------------------
# Global EndgameLookup instance
# ---------------------------------------------------------------------

the_endgames = EndgameLookup()
