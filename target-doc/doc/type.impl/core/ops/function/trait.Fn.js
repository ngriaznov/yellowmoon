(function() {
    var type_impls = Object.fromEntries([["ym",[]],["ym_agents",[]],["ym_color",[]],["ym_core",[]],["ym_gpu",[]]]);
    if (window.register_type_impls) {
        window.register_type_impls(type_impls);
    } else {
        window.pending_type_impls = type_impls;
    }
})()
//{"start":55,"fragment_lengths":[9,17,16,15,14]}