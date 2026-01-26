import sys
import os

nmer=int(sys.argv[1])
somedir=sys.argv[2]
notghost=int(sys.argv[3])


file=open(somedir+os.sep+'type.raw','w')
for i in range(nmer):
    if notghost==i+1:
        file.write('O\n')
        file.write('H\n')
        file.write('H\n')
    else:
        file.write('X_O\n')
        file.write('X_H\n')
        file.write('X_H\n')
file.close()
