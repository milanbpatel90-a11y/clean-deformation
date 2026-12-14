// UI readiness follows the actual camera/pose state, not a one-time startup event.
export function benchmarkState({active,tracking,recording,report}){
 if(recording)return {recordDisabled:false,exportDisabled:true,label:'Cancel benchmark',hint:'Recording in progress.'};
 if(!active)return {recordDisabled:true,exportDisabled:!report,label:'Start paired 10-second test',hint:'Start camera first.'};
 if(!tracking)return {recordDisabled:true,exportDisabled:!report,label:'Start paired 10-second test',hint:'Waiting for a valid face pose. Look at the camera.'};
 return {recordDisabled:false,exportDisabled:!report,label:'Start paired 10-second test',hint:'Ready — hold still and start the paired test.'};
}
