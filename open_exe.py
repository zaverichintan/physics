# !/usr/bin/python

import os, sys

# using command mkdir
a = 'xterm -T "/home/zaverichintan/factorial" -e /usr/bin/cb_console_runner "/home/zaverichintan/factorial"'

b = os.popen(a,'r',1)

print b