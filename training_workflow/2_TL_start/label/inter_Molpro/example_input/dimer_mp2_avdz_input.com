
memory,300,m
gthresh,energy=1.d-8,orbital=1.d-8,grid=1.d-8
symmetry,nosym
orient,noorient
angstrom
geometry={
O     -4.93323 23.8886  12.3158 
H -5.5589905 24.5896    12.0952   
H -5.1048703 23.2063    11.6573   
O  -5.260901 21.0711   11.367399
H  -5.548098 20.974901 12.323101
H        -5.7657 20.4552 10.849 
}
basis=avdz

df-hf
df-mp2-f12
e_tot=energy

dummy,4,5,6
df-hf
df-mp2-f12
e_1=energy

dummy,1,2,3
df-hf
df-mp2-f12
e_2=energy

e_int=e_tot-e_1-e_2
