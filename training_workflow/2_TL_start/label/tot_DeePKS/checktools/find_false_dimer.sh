#!/bin/bash
i=0;
#awk '/False/{print NR}' dimer.out | while read f ; do
while read f;do
    #echo $f
    false_number[$i]=$f
    echo $i ${false_number[$i]}
    let i+=1
done < <(awk '/False/{print NR}' dimer.out)
echo i $i 
echo ${false_number[*]}
j=0;
while read s;do
    echo $s
    start_number[$j]=$s
    let j+=1
done < <(awk '/start/{print NR}' dimer.out)
echo j $j
echo ${start_number[*]}
dimer=$(grep -n "dimer" dimer.out | awk -F: '{print $1}')
echo dimer $dimer
# gamo2_1=$(grep -n "gamo2_1" dimer.out | awk -F: '{print $1}')
# echo gamo2_1 $gamo2_1
# gamo2_2=$(grep -n "gamo2_2" dimer.out | awk -F: '{print $1}')
# echo gamo2_2 $gamo2_2
for elemf in ${false_number[*]};do
    echo $elemf
    if (($elemf < $dimer));then
        echo $(($elemf-${start_number[0]})) >> false_dimer
    # elif (($elemf < $gamo2_1));then
    #     echo $(($elemf-${start_number[1]})) >> false_dimer
    # else
    #     echo $(($elemf-${start_number[2]})) >> false_dimer
    fi
done
python sort_undup.py false_dimer >> false_dimer_f
rm false_dimer

     
