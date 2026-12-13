const fs = require('node:fs');
const yaml = require('/usr/src/node-red/node_modules/js-yaml');
const credentialSecret = process.env.NODE_RED_CREDENTIAL_SECRET;

if (!credentialSecret) {
    throw new Error("NODE_RED_CREDENTIAL_SECRET must be set.");
}

const tank = yaml.load(fs.readFileSync('/etc/wlm/tank.yaml', 'utf8'));
module.exports = {
    credentialSecret,
    functionGlobalContext: { tankConfig: tank },
};
