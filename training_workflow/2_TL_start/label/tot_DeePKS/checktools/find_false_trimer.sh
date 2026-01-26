#!/bin/bash
i=0;
while read f;do
    echo $f
    false_number[$i]=$f
    let i+=1
done < <(awk '/False/{print NR}' trimer.out)
echo i $i 
echo ${false_number[*]}
j=0;
while read s;do
    echo $s
    start_number[$j]=$s
    let j+=1
done < <(awk '/start/{print NR}' trimer.out)
echo j $j
echo ${start_number[*]}
trimer=$(grep -n "trimer" trimer.out | awk -F: '{print $1}')
echo trimer $trimer
# gamo3_1=$(grep -n "gamo3_1" trimer.out | awk -F: '{print $1}')
# echo gamo3_1 $gamo3_1
# gamo3_2=$(grep -n "gamo3_2" trimer.out | awk -F: '{print $1}')
# echo gamo3_2 $gamo3_2
# gamo3_3=$(grep -n "gamo3_3" trimer.out | awk -F: '{print $1}')
# echo gamo3_3 $gamo3_3
for elemf in ${false_number[*]};do
    echo $elemf
    if (($elemf < $trimer));then
        echo $(($elemf-${start_number[0]})) >> false_trimer
    # elif (($elemf < $gamo3_1));then
    #     echo $(($elemf-${start_number[1]})) >> false_trimer
    # elif (($elemf < $gamo3_2));then
    #     echo $(($elemf-${start_number[2]})) >> false_trimer
    # else
    #     echo $(($elemf-${start_number[3]})) >> false_trimer
    fi
done
python sort_undup.py false_trimer >> false_trimer_f
rm false_trimer

     
