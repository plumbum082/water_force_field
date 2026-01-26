#!/bin/bash
ln -s ../../collect/data_pos_candidate.pickle ./
python coord2com_cc.py
python coord2com_mp2d.py
python coord2com_mp2t.py


