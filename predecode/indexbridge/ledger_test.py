"""Small test wrapper. No network or browser session is required."""
import subprocess
if __name__=='__main__':subprocess.run(['node','ledger_check.js'],check=True)
