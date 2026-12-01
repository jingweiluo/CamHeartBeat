"""Explicit PhysDrive directory adapter; generated drafts need synchronization review."""
from pathlib import Path

from .experiment import write_json


def physdrive_manifest(root,output,resp_fs,resp_key,modality='rgb',confirm_sync=False,
                       video_fs=30,subject_parent=2):
    root=Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'Dataset directory does not exist: {root}')
    if resp_fs <= 0 or video_fs <= 0 or subject_parent < 1:
        raise ValueError('Explicit positive sampling rates and subject_parent required')
    names={'rgb':{'rgb.mp4'},'nir':{'ir.mp4','nir.mp4'},'both':{'rgb.mp4','ir.mp4','nir.mp4'}}[modality]
    records=[]
    unmatched=[]
    for video in sorted(root.rglob('*.mp4')):
        if video.name.lower() not in names:
            continue
        candidates=[p for p in video.parent.rglob('*') if p.is_file() and p.name.lower()=='resp.mat']
        if len(candidates)!=1:
            unmatched.append(str(video))
            continue
        subject=video.parents[subject_parent-1].name
        records.append(dict(dataset='physdrive',subject='physdrive:'+subject,
            session=video.parent.name+'_'+video.stem,video=str(video),
            resp=str(candidates[0]),resp_fs=resp_fs,resp_key=resp_key,resp_offset_s=0,
            sync_confirmed=confirm_sync,video_is_face_crop=False,face_scale=1.5,
            face_detection_mode='static',
            video_fs=video_fs,video_time_assumption='frame_index/fs',
            notes='Review subject identity, timestamps, offsets and MAT key before prepare.'))
    if not records:
        raise ValueError('No paired PhysDrive RGB/IR video + RESP.mat found; run audit and build explicit manifest')
    write_json(output,dict(records=records,unmatched_videos=unmatched,
        warning='Candidate pairs only; supplied rates/key and uniform video timing must be verified.'))
    return len(records)
