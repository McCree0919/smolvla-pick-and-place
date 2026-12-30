"""Offline simulator entry points for collecting and checking physical starts."""
import os, sys, runpy
from stage6.offline import guard

def main():
    sys.addaudithook(guard)
    name = sys.argv.pop(1)
    if name not in ('draw','consistent'):
        raise ValueError(name)
    runpy.run_module('stage6c.'+name,run_name='__main__')
if __name__=='__main__':main()
