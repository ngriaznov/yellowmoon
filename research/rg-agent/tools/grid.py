import sys
from PIL import Image,ImageDraw
im=Image.open(sys.argv[1]).convert('RGB'); d=ImageDraw.Draw(im); W,H=im.size
for i in range(1,10):
    d.line([(W*i/10,0),(W*i/10,H)],fill=(255,255,0)); d.line([(0,H*i/10),(W,H*i/10)],fill=(255,255,0))
    d.text((W*i/10+2,2),str(i/10),fill=(255,255,0)); d.text((2,H*i/10+2),str(i/10),fill=(255,255,0))
im.save(sys.argv[2])
