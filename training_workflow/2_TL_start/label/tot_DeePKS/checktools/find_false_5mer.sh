#!/bin/bash
i=0;
while read f;do
    echo $f
    false_number[$i]=$f
    let i+=1
done < <(awk '/False/{print NR}' 5mer.out)
echo i $i 
#echo ${false_number[*]}
j=0;
while read s;do
    echo $s
    start_number[$j]=$s
    let j+=1
done < <(awk '/start/{print NR}' 5mer.out)
echo j $j
#echo ${start_number[*]}
pentamer=$(grep -n "5mer" 5mer.out | awk -F: '{print $1}')
echo 5mer ${pentamer}
# gamo5_1=$(grep -n "gamo5_1" 5mer.out | awk -F: '{print $1}')
# echo gamo5_1 $gamo5_1
# gamo5_2=$(grep -n "gamo5_2" 5mer.out | awk -F: '{print $1}')
# echo gamo5_2 $gamo5_2
# gamo5_3=$(grep -n "gamo5_3" 5mer.out | awk -F: '{print $1}')
# echo gamo5_3 $gamo5_3
# gamo5_4=$(grep -n "gamo5_4" 5mer.out | awk -F: '{print $1}')
# echo gamo5_4 $gamo5_4
# gamo5_5=$(grep -n "gamo5_5" 5mer.out | awk -F: '{print $1}')
# echo gamo5_5 $gamo5_5
for elemf in ${false_number[*]};do
    if (($elemf < $pentamer));then
        echo $(($elemf-${start_number[0]})) >> false_5mer
    # elif (($elemf < $gamo5_1));then
    #     echo $(($elemf-${start_number[1]})) >> false_5mer
    # elif (($elemf < $gamo5_2));then
    #     echo $(($elemf-${start_number[2]})) >> false_5mer
    # elif (($elemf < $gamo5_3));then
    #     echo $(($elemf-${start_number[3]})) >> false_5mer
    # elif (($elemf < $gamo5_4));then
    #     echo $(($elemf-${start_number[4]})) >> false_5mer
    # else
    #     echo $(($elemf-${start_number[5]})) >> false_5mer
    fi
done
python sort_undup.py false_5mer >> false_5mer_f
rm false_5mer
