(function() {
    var type_impls = Object.fromEntries([["ym",[]],["ym_color",[]],["ym_gpu",[]],["ym_ml",[]]]);
    if (window.register_type_impls) {
        window.register_type_impls(type_impls);
    } else {
        window.pending_type_impls = type_impls;
    }
})()
//{"start":55,"fragment_lengths":[9,16,14,13]}